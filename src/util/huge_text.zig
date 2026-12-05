//! Remap the executable `.text` segment onto 2 MB anonymous Transparent Huge Pages
//! at single-threaded process startup (Linux x86_64 only).
//!
//! When `CONFIG_READ_ONLY_THP_FOR_FS` is disabled (the Ubuntu/WSL2 default), the
//! kernel maps file-backed `.text` as ~600 scattered 4 KB physical pages. On Zen
//! microarchitectures, random 4 KB physical page coloring causes repeatable
//! physical-index L1I/L2 cache-set conflicts (measured +94% L1I misses / -6.6%
//! cycles between bit-identical binaries on different inodes) plus iTLB pressure.
//!
//! With `exe.link_z_max_page_size = 2 MiB`, `.text` starts on a 2 MB boundary
//! and leaves a clean gap before `.got`/`.data`. Before any worker thread exists,
//! `remap()` copies `.text` into a temporary anonymous buffer, runs a small
//! position-independent trampoline on a separate 4 KB page that remaps `.text`
//! `MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED`, advises `MADV_HUGEPAGE`, copies
//! the exact bytes back (faulting in contiguous 2 MB huge pages), runs
//! `MADV_COLLAPSE` (best effort), and restores strict `PROT_READ | PROT_EXEC`.
//!
//! Safety: single-threaded startup only, verifies exact 2 MB start alignment and
//! non-overlap with the next VMA via `/proc/self/maps`, no-ops cleanly if THP is
//! disabled (`never`), on non-Linux/non-x86_64 targets, or when `ZQ_NO_HUGE_TEXT`
//! is set in the environment.

const std = @import("std");
const builtin = @import("builtin");
const hugealloc = @import("hugealloc.zig");

const HUGE_BYTES: usize = hugealloc.HUGE_PAGE_BYTES;
const MAX_TEXT_MAP_BYTES: usize = 16 * 1024 * 1024;

/// Position-independent x86_64 SysV trampoline:
///   fn(base: usize, map_len: usize, copy_dst: usize, tmp: usize, copy_len: usize) callconv(.c) i32
/// Performs mmap(MAP_FIXED|MAP_ANON|RW) -> madvise(MADV_HUGEPAGE) ->
/// rep movsb(copy_dst, tmp, copy_len) -> madvise(MADV_COLLAPSE) ->
/// mprotect(PROT_READ|PROT_EXEC) without touching `.text` or `.rodata`.
const TRAMPOLINE_X86_64 = [_]u8{
    0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x49, 0x89, 0xfc,
    0x49, 0x89, 0xf5, 0x48, 0x89, 0xd3, 0x49, 0x89, 0xce, 0x4d, 0x89, 0xc7,
    0xb8, 0x09, 0x00, 0x00, 0x00, 0x4c, 0x89, 0xe7, 0x4c, 0x89, 0xee, 0xba,
    0x03, 0x00, 0x00, 0x00, 0x41, 0xba, 0x32, 0x00, 0x00, 0x00, 0x49, 0xc7,
    0xc0, 0xff, 0xff, 0xff, 0xff, 0x45, 0x31, 0xc9, 0x0f, 0x05, 0x4c, 0x39,
    0xe0, 0x75, 0x46, 0xb8, 0x1c, 0x00, 0x00, 0x00, 0x4c, 0x89, 0xe7, 0x4c,
    0x89, 0xee, 0xba, 0x0e, 0x00, 0x00, 0x00, 0x0f, 0x05, 0xfc, 0x48, 0x89,
    0xdf, 0x4c, 0x89, 0xf6, 0x4c, 0x89, 0xf9, 0xf3, 0xa4, 0xb8, 0x1c, 0x00,
    0x00, 0x00, 0x4c, 0x89, 0xe7, 0x4c, 0x89, 0xee, 0xba, 0x19, 0x00, 0x00,
    0x00, 0x0f, 0x05, 0xb8, 0x0a, 0x00, 0x00, 0x00, 0x4c, 0x89, 0xe7, 0x4c,
    0x89, 0xee, 0xba, 0x05, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x31, 0xc0, 0xeb,
    0x05, 0xb8, 0xff, 0xff, 0xff, 0xff, 0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d,
    0x41, 0x5c, 0x5b, 0xc3,
};

const TrampFn = *const fn (usize, usize, usize, usize, usize) callconv(.c) i32;

const TextVma = struct {
    prev_end: usize,
    start: usize,
    end: usize,
    next_start: usize,
};

fn parseTextVma(maps_text: []const u8, target_addr: usize) ?TextVma {
    var it = std.mem.splitScalar(u8, maps_text, '\n');
    var found: ?TextVma = null;
    var last_end: usize = 0;
    while (it.next()) |line| {
        if (line.len == 0) continue;
        const dash = std.mem.indexOfScalar(u8, line, '-') orelse continue;
        const space = std.mem.indexOfScalarPos(u8, line, dash + 1, ' ') orelse continue;
        const start = std.fmt.parseInt(usize, line[0..dash], 16) catch continue;
        const end = std.fmt.parseInt(usize, line[dash + 1 .. space], 16) catch continue;
        if (found) |*vma| {
            vma.next_start = start;
            return vma.*;
        }
        if (target_addr >= start and target_addr < end) {
            if (space + 5 > line.len) return null;
            if (!std.mem.eql(u8, line[space + 1 .. space + 5], "r-xp")) return null;
            found = .{
                .prev_end = last_end,
                .start = start,
                .end = end,
                .next_start = std.math.maxInt(usize),
            };
        }
        last_end = end;
    }
    return found;
}

/// Best-effort remap of `.text` onto 2 MB anonymous huge pages. Must only be
/// called once during single-threaded process startup.
pub fn remap() void {
    if (comptime builtin.os.tag != .linux or builtin.cpu.arch != .x86_64) return;
    if (std.posix.getenv("ZQ_NO_HUGE_TEXT") != null) return;

    hugealloc.ensureThpAllowed();
    var thp_buf: [64]u8 = undefined;
    if (hugealloc.thpEnabledSetting(&thp_buf)) |setting| {
        if (std.mem.indexOf(u8, setting, "[never]") != null) return;
    }

    var maps_buf: [16 * 1024]u8 = undefined;
    const file = std.fs.openFileAbsolute("/proc/self/maps", .{}) catch return;
    defer file.close();
    const nread = file.readAll(&maps_buf) catch return;
    if (nread == maps_buf.len) return;
    const vma = parseTextVma(maps_buf[0..nread], @intFromPtr(&remap)) orelse return;

    if (vma.end <= vma.start) return;
    const base = std.mem.alignBackward(usize, vma.start, HUGE_BYTES);
    const map_end = std.mem.alignForward(usize, vma.end, HUGE_BYTES);
    if (base < vma.prev_end or map_end > vma.next_start) return;
    const map_len = map_end - base;
    const copy_len = vma.end - vma.start;
    if (map_len == 0 or map_len > MAX_TEXT_MAP_BYTES) return;

    const tmp = std.posix.mmap(
        null,
        copy_len,
        std.posix.PROT.READ | std.posix.PROT.WRITE,
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    ) catch return;
    defer std.posix.munmap(tmp);

    const src: [*]const u8 = @ptrFromInt(vma.start);
    @memcpy(tmp[0..copy_len], src[0..copy_len]);

    const tramp_page = std.posix.mmap(
        null,
        4096,
        std.posix.PROT.READ | std.posix.PROT.WRITE,
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    ) catch return;
    defer std.posix.munmap(tramp_page);

    @memcpy(tramp_page[0..TRAMPOLINE_X86_64.len], &TRAMPOLINE_X86_64);
    std.posix.mprotect(tramp_page, std.posix.PROT.READ | std.posix.PROT.EXEC) catch return;

    const tramp_fn: TrampFn = @ptrCast(tramp_page.ptr);
    _ = tramp_fn(base, map_len, vma.start, @intFromPtr(tmp.ptr), copy_len);
}

test "parseTextVma locates matching r-xp segment and surrounding VMA bounds" {
    const sample =
        \\01000000-098bd000 r--p 00000000 08:30 1 /zigqueen
        \\09abc000-09d1a000 r-xp 088bc000 08:30 1 /zigqueen
        \\09f19000-09f1a000 r--p 08b19000 08:30 1 /zigqueen
        \\
    ;
    const vma = parseTextVma(sample, 0x09ad2340).?;
    try std.testing.expectEqual(@as(usize, 0x098bd000), vma.prev_end);
    try std.testing.expectEqual(@as(usize, 0x09abc000), vma.start);
    try std.testing.expectEqual(@as(usize, 0x09d1a000), vma.end);
    try std.testing.expectEqual(@as(usize, 0x09f19000), vma.next_start);
    try std.testing.expect(parseTextVma(sample, 0x01001000) == null);
}
