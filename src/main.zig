const std = @import("std");
const attacks = @import("movegen/attacks.zig");
const bench = @import("tools/bench.zig");
const bitboard = @import("core/bitboard.zig");
const build_options = @import("build_options");
const datagen = @import("tools/datagen.zig");
const fen = @import("core/fen.zig");
const history_report = @import("tools/history_report.zig");
const legal = @import("movegen/legal.zig");
const make_unmake = @import("movegen/make_unmake.zig");
const move = @import("core/move.zig");
const move_diag = @import("tools/move_diag.zig");
const nnue_dump = @import("tools/nnue_dump.zig");
const perft = @import("movegen/perft.zig");
const piece = @import("core/piece.zig");
const position = @import("core/position.zig");
const pseudo = @import("movegen/pseudo_legal.zig");
const root_trace = @import("tools/root_trace.zig");
const raw_search_probe = @import("tools/raw_search_probe.zig");
const relabel = @import("tools/relabel.zig");
const search_engine = @import("search/engine.zig");
const search_profile = @import("tools/search_profile.zig");
const search_profile_sequence = @import("tools/search_profile_sequence.zig");
const square = @import("core/square.zig");
const stability = @import("tools/stability.zig");
const threats = @import("eval/threats.zig");
const fullthreats = @import("eval/fullthreats.zig");
const pawnpairs = @import("eval/pawnpairs.zig");
const ft6_stats = @import("tools/ft6_stats.zig");
const time_profile = @import("tools/time_profile.zig");
const types = @import("core/types.zig");
const uci = @import("uci/protocol.zig");
const zobrist = @import("core/zobrist.zig");

pub fn main() !void {
    // Remap `.text` onto 2 MiB huge pages before any threads exist (Linux x86_64).
    @import("util/huge_text.zig").remap();
    // Prewarm before dispatch/spawn. Engine constructors remain the safety boundary.
    @import("search/startup.zig").ensure();
    defer if (build_options.pgo_dump) @import("tools/pgo_dump.zig").dump();
    var args = try std.process.argsWithAllocator(std.heap.page_allocator);
    defer args.deinit();

    _ = args.next();
    const mode = args.next() orelse {
        try uci.run();
        return;
    };

    var stdout_buffer: [512 * 1024]u8 = undefined;
    var stdout_writer = std.fs.File.stdout().writer(&stdout_buffer);
    const stdout = &stdout_writer.interface;

    if (std.mem.eql(u8, mode, "ft6_stats")) {
        const depth = if (args.next()) |t| try std.fmt.parseInt(u8, t, 10) else 3;
        try ft6_stats.run(stdout, depth);
        try stdout.flush();
        return;
    }

    if (std.mem.eql(u8, mode, "perft")) {
        const depth_text = args.next() orelse return error.InvalidCommand;
        const depth = try std.fmt.parseInt(u32, depth_text, 10);
        const pos = try parsePositionArg(args.next());
        try stdout.print("nodes {d}\n", .{perft.perft(&pos, depth)});
        try stdout.flush();
        return;
    }

    if (std.mem.eql(u8, mode, "bench")) {
        const depth = if (args.next()) |depth_text| try std.fmt.parseInt(u16, depth_text, 10) else 5;
        const pos = try parsePositionArg(args.next());
        const eval_options = try parseEvalOptions(args.next(), args.next());
        try bench.runWithOptions(stdout, &pos, depth, eval_options);
        try stdout.flush();
        return;
    }

    if (std.mem.eql(u8, mode, "datagen")) {
        const seed_text = args.next() orelse return error.InvalidCommand;
        const seed = try std.fmt.parseInt(u64, seed_text, 10);
        const games_text = args.next() orelse return error.InvalidCommand;
        const games = try std.fmt.parseInt(u64, games_text, 10);
        const out_path = args.next() orelse return error.InvalidCommand;
        var nodes_per_move: u64 = datagen.default_nodes_per_move;
        var random_plies: u32 = datagen.default_random_plies;
        var hash_mb: u32 = datagen.default_hash_mb;
        var threads: u32 = 1;
        // Tablebases are REQUIRED (2026-08-13 gate): datagen.runThreaded
        // refuses to start unless one of these is set. There is deliberately no
        // default path and no env-var fallback — the launcher must say it.
        var tb_options = datagen.TbOptions{};
        var positional: usize = 0;
        while (args.next()) |text| {
            if (std.mem.eql(u8, text, "--threads")) {
                const count_text = args.next() orelse return error.InvalidCommand;
                threads = try std.fmt.parseInt(u32, count_text, 10);
                continue;
            }
            if (std.mem.eql(u8, text, "--hash")) {
                const hash_text = args.next() orelse return error.InvalidCommand;
                hash_mb = try std.fmt.parseInt(u32, hash_text, 10);
                continue;
            }
            if (std.mem.eql(u8, text, "--syzygy")) {
                tb_options.path = args.next() orelse return error.InvalidCommand;
                continue;
            }
            if (std.mem.eql(u8, text, "--allow-no-syzygy")) {
                tb_options.allow_none = true;
                continue;
            }
            switch (positional) {
                0 => nodes_per_move = try std.fmt.parseInt(u64, text, 10),
                1 => random_plies = try std.fmt.parseInt(u32, text, 10),
                else => return error.InvalidCommand,
            }
            positional += 1;
        }
        try datagen.runThreaded(stdout, seed, games, out_path, nodes_per_move, random_plies, hash_mb, threads, tb_options);
        try stdout.flush();
        return;
    }

    if (std.mem.eql(u8, mode, "relabel")) {
        const input_path = args.next() orelse return error.InvalidCommand;
        var opts = relabel.Options{
            .input_path = input_path,
            .out_path = "relabel.csv",
            .nodes = 6000,
            .hash_mb = 4,
            .threads = 1,
            .tag = "relabel",
            .warm = false,
        };
        while (args.next()) |text| {
            if (std.mem.eql(u8, text, "--nodes")) {
                opts.nodes = try std.fmt.parseInt(u64, args.next() orelse return error.InvalidCommand, 10);
            } else if (std.mem.eql(u8, text, "--hash")) {
                opts.hash_mb = try std.fmt.parseInt(u32, args.next() orelse return error.InvalidCommand, 10);
            } else if (std.mem.eql(u8, text, "--threads")) {
                opts.threads = try std.fmt.parseInt(u32, args.next() orelse return error.InvalidCommand, 10);
            } else if (std.mem.eql(u8, text, "--out")) {
                opts.out_path = args.next() orelse return error.InvalidCommand;
            } else if (std.mem.eql(u8, text, "--tag")) {
                opts.tag = args.next() orelse return error.InvalidCommand;
            } else if (std.mem.eql(u8, text, "--warm")) {
                opts.warm = true;
            } else if (std.mem.eql(u8, text, "--header")) {
                try stdout.print("{s}", .{relabel.csv_header});
            } else return error.InvalidCommand;
        }
        try stdout.flush();
        try relabel.run(stdout, opts);
        try stdout.flush();
        return;
    }

    if (std.mem.eql(u8, mode, "result_backfill")) {
        const result_backfill = @import("tools/result_backfill.zig");
        const allocator = std.heap.page_allocator;
        // <list-file> holds "<path>\t<max_lines>" per line (max_lines 0 = whole file)
        const list_path = args.next() orelse return error.InvalidCommand;
        var out_dir: []const u8 = "";
        var threads: u32 = 1;
        var opts = result_backfill.Options{
            .input_path = "",
            .output_path = "",
            .tb_path = "",
            .max_lines = 0,
            .hmc_cutoff = 90,
            .dry_run = true,
        };
        while (args.next()) |text| {
            if (std.mem.eql(u8, text, "--out-dir")) {
                out_dir = args.next() orelse return error.InvalidCommand;
                opts.dry_run = false;
            } else if (std.mem.eql(u8, text, "--tb")) {
                opts.tb_path = args.next() orelse return error.InvalidCommand;
            } else if (std.mem.eql(u8, text, "--threads")) {
                threads = try std.fmt.parseInt(u32, args.next() orelse return error.InvalidCommand, 10);
            } else if (std.mem.eql(u8, text, "--hmc-cutoff")) {
                opts.hmc_cutoff = try std.fmt.parseInt(u16, args.next() orelse return error.InvalidCommand, 10);
            } else return error.InvalidCommand;
        }
        const list = try std.fs.cwd().readFileAlloc(allocator, list_path, 64 << 20);
        defer allocator.free(list);
        var paths = std.ArrayList([]const u8){};
        defer paths.deinit(allocator);
        var caps = std.ArrayList(u64){};
        defer caps.deinit(allocator);
        var it = std.mem.splitScalar(u8, list, '\n');
        while (it.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \r\t");
            if (line.len == 0 or line[0] == '#') continue;
            const tab = std.mem.indexOfScalar(u8, line, '\t');
            if (tab) |t| {
                try paths.append(allocator, line[0..t]);
                try caps.append(allocator, try std.fmt.parseInt(u64, std.mem.trim(u8, line[t + 1 ..], " "), 10));
            } else {
                try paths.append(allocator, line);
                try caps.append(allocator, 0);
            }
        }
        try result_backfill.run(stdout, paths.items, out_dir, opts, caps.items, threads);
        try stdout.flush();
        return;
    }

    if (std.mem.eql(u8, mode, "tb_rescore")) {
        const tb_rescore = @import("tools/tb_rescore.zig");
        const input_path = args.next() orelse return error.InvalidCommand;
        var opts = tb_rescore.Options{
            .input_path = input_path,
            .output_path = "",
            .tb_path = "",
            .threads = 1,
            .win_cp = 10_000,
            .keep_result = false,
            .dry_run = true,
        };
        while (args.next()) |text| {
            if (std.mem.eql(u8, text, "--out")) {
                opts.output_path = args.next() orelse return error.InvalidCommand;
                opts.dry_run = false;
            } else if (std.mem.eql(u8, text, "--tb")) {
                opts.tb_path = args.next() orelse return error.InvalidCommand;
            } else if (std.mem.eql(u8, text, "--threads")) {
                opts.threads = try std.fmt.parseInt(u32, args.next() orelse return error.InvalidCommand, 10);
            } else if (std.mem.eql(u8, text, "--win-cp")) {
                opts.win_cp = try std.fmt.parseInt(i16, args.next() orelse return error.InvalidCommand, 10);
            } else if (std.mem.eql(u8, text, "--keep-result")) {
                opts.keep_result = true;
            } else return error.InvalidCommand;
        }
        try tb_rescore.run(stdout, opts);
        try stdout.flush();
        return;
    }

    if (std.mem.eql(u8, mode, "move_diag")) {
        const pos = try parsePositionArg(args.next());
        try move_diag.run(stdout, &pos);
        try stdout.flush();
        return;
    }

    if (std.mem.eql(u8, mode, "nnue_dump")) {
        const net_arg = args.next() orelse return error.InvalidCommand;
        const fen_file = args.next() orelse return error.InvalidCommand;
        const net_path: ?[]const u8 = if (std.mem.eql(u8, net_arg, "<default>") or std.mem.eql(u8, net_arg, "<builtin>")) null else net_arg;
        try nnue_dump.run(stdout, net_path, fen_file);
        try stdout.flush();
        return;
    }

    if (std.mem.eql(u8, mode, "root_trace")) {
        const depth = if (args.next()) |depth_text| try std.fmt.parseInt(u16, depth_text, 10) else 3;
        const pos = try parsePositionArg(args.next());
        try root_trace.run(stdout, &pos, depth);
        try stdout.flush();
        return;
    }

    if (std.mem.eql(u8, mode, "search_profile")) {
        const depth = if (args.next()) |depth_text| try std.fmt.parseInt(u16, depth_text, 10) else 3;
        const pos = try parsePositionArg(args.next());
        const eval_options = try parseEvalOptions(args.next(), args.next());
        try search_profile.runWithOptions(stdout, &pos, depth, eval_options);
        try stdout.flush();
        return;
    }

    if (std.mem.eql(u8, mode, "raw_search_probe")) {
        const depth = if (args.next()) |depth_text| try std.fmt.parseInt(u16, depth_text, 10) else 3;
        const pos = try parsePositionArg(args.next());
        const eval_options = try parseEvalOptions(args.next(), args.next());
        try raw_search_probe.runWithOptions(stdout, &pos, depth, eval_options);
        try stdout.flush();
        return;
    }

    if (std.mem.eql(u8, mode, "search_profile_sequence")) {
        const depth = if (args.next()) |depth_text| try std.fmt.parseInt(u16, depth_text, 10) else 3;
        const fen_file = args.next() orelse return error.InvalidFen;
        const eval_options = try parseEvalOptions(args.next(), args.next());
        try search_profile_sequence.runFileWithOptions(stdout, fen_file, depth, eval_options);
        try stdout.flush();
        return;
    }

    if (std.mem.eql(u8, mode, "time_profile")) {
        const movetime_ms = if (args.next()) |movetime_text| try std.fmt.parseInt(u64, movetime_text, 10) else 500;
        const pos = try parsePositionArg(args.next());
        const eval_options = try parseEvalOptions(args.next(), args.next());
        try time_profile.runWithOptions(stdout, &pos, movetime_ms, eval_options);
        try stdout.flush();
        return;
    }

    if (std.mem.eql(u8, mode, "time_profile_tc")) {
        const wtime_ms = if (args.next()) |text| try std.fmt.parseInt(u64, text, 10) else 3000;
        const btime_ms = if (args.next()) |text| try std.fmt.parseInt(u64, text, 10) else wtime_ms;
        const winc_ms = if (args.next()) |text| try std.fmt.parseInt(u64, text, 10) else 0;
        const binc_ms = if (args.next()) |text| try std.fmt.parseInt(u64, text, 10) else winc_ms;
        const pos = try parsePositionArg(args.next());
        const eval_options = try parseEvalOptions(args.next(), args.next());
        try time_profile.runSuddenDeathWithOptions(stdout, &pos, wtime_ms, btime_ms, winc_ms, binc_ms, eval_options);
        try stdout.flush();
        return;
    }

    if (std.mem.eql(u8, mode, "stability")) {
        const iterations = if (args.next()) |count_text| try std.fmt.parseInt(u8, count_text, 10) else 3;
        try stability.run(stdout, iterations);
        try stdout.flush();
        return;
    }

    return error.InvalidCommand;
}

fn parsePositionArg(arg: ?[]const u8) !position.Position {
    const text = arg orelse return fen.startpos();
    if (std.mem.eql(u8, text, "startpos")) return fen.startpos();
    const pos = try fen.parse(text);
    // Every FEN-argument mode evaluates or searches this board (Position.hasBackRankPawn).
    if (pos.hasBackRankPawn()) return error.InvalidPiecePlacement;
    return pos;
}

fn parseEvalOptions(eval_file_path_text: ?[]const u8, nnue_scale_text: ?[]const u8) !search_engine.EvalOptions {
    const eval_file_path = if (eval_file_path_text) |text| blk: {
        const trimmed = std.mem.trim(u8, text, " \t\r\n");
        if (trimmed.len == 0 or std.mem.eql(u8, trimmed, "<default>") or std.mem.eql(u8, trimmed, "<none>")) {
            break :blk null;
        }
        break :blk trimmed;
    } else null;
    const nnue_scale_percent = if (nnue_scale_text) |text|
        try std.fmt.parseInt(u16, text, 10)
    else
        search_engine.default_nnue_scale_percent;
    return .{
        .nnue_scale_percent = nnue_scale_percent,
        .eval_file_path = eval_file_path,
        // A scale given on the command line is explicit even when it equals the default.
        .scale_explicit = nnue_scale_text != null,
    };
}

test "parse eval options defaults to the builtin net at the default scale" {
    const options = try parseEvalOptions(null, null);
    // Reference the single-source constant, not a literal — the default is per-net
    // tuned and changes across releases (44 -> 54 -> 62).
    try std.testing.expectEqual(search_engine.default_nnue_scale_percent, options.nnue_scale_percent);
    try std.testing.expectEqual(@as(?[]const u8, null), options.eval_file_path);
}

test "parse eval options reads scale and eval file" {
    const options = try parseEvalOptions("<builtin>", "50");
    try std.testing.expectEqual(@as(u16, 50), options.nnue_scale_percent);
    try std.testing.expectEqualStrings("<builtin>", options.eval_file_path.?);
}

test "a command-line scale equal to the default is explicit; no scale is not" {
    try std.testing.expectEqual(@as(?bool, true), (try parseEvalOptions(null, "44")).scale_explicit);
    try std.testing.expectEqual(@as(?bool, false), (try parseEvalOptions(null, null)).scale_explicit);
}

test "parse eval options treats default sentinel as no override" {
    const options = try parseEvalOptions("<default>", "100");
    try std.testing.expectEqual(@as(u16, 100), options.nnue_scale_percent);
    try std.testing.expectEqual(@as(?[]const u8, null), options.eval_file_path);
}

test "a FEN argument with a pawn on rank 1 or 8 is rejected" {
    // Audit B (E-BACKRANK-PAWN, user decision 1): bench and the other CLI
    // modes panicked a safe build on these boards.
    for ([_][]const u8{
        "r3k3/8/8/8/8/8/1n6/P3K2R w - - 0 1",
        "1p2k3/2N5/8/8/8/8/8/4K3 w - - 0 1",
    }) |text| try std.testing.expectError(error.InvalidPiecePlacement, parsePositionArg(text));
    const no_pawn = try parsePositionArg("r3k3/8/8/8/8/8/1n6/4K2R w - - 0 1");
    try std.testing.expectEqual(@as(u8, 0), no_pawn.countPieces(.white, .pawn));
    _ = try parsePositionArg("4k3/P7/8/8/8/8/p7/4K3 w - - 0 1");
    _ = try parsePositionArg("startpos");
    _ = try parsePositionArg(null);
}

test "root modules compile" {
    _ = @import("tb/tb.zig");
    _ = @import("util/shared_blob.zig");
    _ = @import("eval/net_share.zig");
    _ = attacks;
    _ = bench;
    _ = bitboard;
    _ = datagen;
    _ = fen;
    _ = history_report;
    _ = legal;
    _ = make_unmake;
    _ = move;
    _ = move_diag;
    _ = nnue_dump;
    _ = perft;
    _ = piece;
    _ = position;
    _ = pseudo;
    _ = root_trace;
    _ = raw_search_probe;
    // Its parser test covers the back-rank pawn skip (E-BACKRANK-PAWN).
    _ = relabel;
    _ = search_profile;
    _ = search_profile_sequence;
    _ = square;
    _ = stability;
    _ = threats;
    _ = fullthreats;
    _ = pawnpairs;
    _ = time_profile;
    _ = types;
    _ = uci;
    _ = zobrist;
}
