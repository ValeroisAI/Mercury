// Independent end-to-end harness for mercury_fpga_cluster
// (ADDR_BITS=6, BANKS=4, GROUP_TERMS=2).
//
// A scripted, handshake-driven driver (no assumed latencies) exercises the
// cluster through its public ports only, and an independent scoreboard checks
// every observable result. The script ROM below lists every step in order.
// See scripts/check_fpga_cluster_rtl.py for how the bounded run is executed.
// Memory map (words): sources 8..27 and a copy of group data at 56..63,
// destinations 32..37, 44..54, byte-mask scratch 40..41, sentinel 0xdeadbeef.
// Source records are [scale_a, scale_b, pair0, pair1]; pair word =
// {16'hc3a5, b[7:0], a[7:0]} (the upper halfword is junk that must be ignored).
//
// Checked: exact FP32 answers (two groups with scales, E4M3/E5M2 flag
// combinations); host byte-strobe writes; held read responses; command and
// wait-token handshakes (completion after the destination write is visible,
// retired and post-reset tokens stale, errors issue no token); invalid and
// edge-of-memory spans (including ADDR_BITS-wrap); reset flushing control but
// not SRAM; eight back-to-back commands with distinct outstanding tokens.
`ifdef FPGA_CLUSTER_SIM
`define CHECK(cond) if (!(cond)) begin         $display("FAIL cycle=%0d pc=%0d kind=%0d line=%0d: %s", cycle, pc, kind, `__LINE__, `"cond`");         errors <= errors + 1; end
`define CHECK_BLOCK always @(negedge clk)
`else
`define CHECK(cond) assert(cond)
`define CHECK_BLOCK always @*
`endif

module fpga_cluster_tb (
    input wire clk,
    input wire rst
);
`ifdef LAST_CYCLE
    localparam integer LAST = `LAST_CYCLE;
`else
    localparam integer LAST = 2000;
`endif
    localparam integer ADDR_BITS = 6;
    localparam [3:0] K_HW = 0, K_HR = 1, K_HRH = 2, K_CMD = 3, K_WAITR = 4, K_WAITS = 5,
                     K_RST = 6, K_IDLE = 7, K_BURST = 8, K_DONE = 9, K_PWAIT = 10;

    reg initialized = 0;
    integer errors = 0;
    reg [7:0] pc;
    reg [11:0] cycle;
    reg [11:0] op_cycles;
    reg [7:0] cnt;
    reg phase;
    reg [7:0] stall_cnt, gap_cnt;
    reg wait_seen, req_late;

    // ---------------- script ROM ----------------
    reg [3:0] kind;
    reg [5:0] f_addr, f_src, f_dst, f_grp;
    reg [31:0] f_data, f_exp;
    reg [3:0] f_strb, f_t;
    reg [7:0] f_n;
    reg f_afmt, f_bfmt, f_err, f_flag;
    always @* begin
        kind = K_DONE; f_addr = 0; f_src = 0; f_dst = 0; f_grp = 0; f_data = 0; f_exp = 0;
        f_strb = 0; f_t = 0; f_n = 0; f_afmt = 0; f_bfmt = 0; f_err = 0; f_flag = 0;
        case (pc)
            8'd0: begin kind = K_HW; f_addr = 8; f_data = 32'h40000000; f_strb = 15; end
            8'd1: begin kind = K_HW; f_addr = 9; f_data = 32'h3f400000; f_strb = 15; end
            8'd2: begin kind = K_HW; f_addr = 10; f_data = 32'hc3a5403c; f_strb = 15; end
            8'd3: begin kind = K_HW; f_addr = 11; f_data = 32'hc3a53830; f_strb = 15; end
            8'd4: begin kind = K_HW; f_addr = 12; f_data = 32'h3f000000; f_strb = 15; end
            8'd5: begin kind = K_HW; f_addr = 13; f_data = 32'hc0400000; f_strb = 15; end
            8'd6: begin kind = K_HW; f_addr = 14; f_data = 32'hc3a54444; f_strb = 15; end
            8'd7: begin kind = K_HW; f_addr = 15; f_data = 32'hc3a528b8; f_strb = 15; end
            8'd8: begin kind = K_HW; f_addr = 16; f_data = 32'h3f800000; f_strb = 15; end
            8'd9: begin kind = K_HW; f_addr = 17; f_data = 32'h3f800000; f_strb = 15; end
            8'd10: begin kind = K_HW; f_addr = 18; f_data = 32'hc3a54042; f_strb = 15; end
            8'd11: begin kind = K_HW; f_addr = 19; f_data = 32'hc3a53cb8; f_strb = 15; end
            8'd12: begin kind = K_HW; f_addr = 20; f_data = 32'h40800000; f_strb = 15; end
            8'd13: begin kind = K_HW; f_addr = 21; f_data = 32'h3e800000; f_strb = 15; end
            8'd14: begin kind = K_HW; f_addr = 22; f_data = 32'hc3a54240; f_strb = 15; end
            8'd15: begin kind = K_HW; f_addr = 23; f_data = 32'hc3a5b838; f_strb = 15; end
            8'd16: begin kind = K_HW; f_addr = 24; f_data = 32'hbf800000; f_strb = 15; end
            8'd17: begin kind = K_HW; f_addr = 25; f_data = 32'hbf800000; f_strb = 15; end
            8'd18: begin kind = K_HW; f_addr = 26; f_data = 32'hc3a54242; f_strb = 15; end
            8'd19: begin kind = K_HW; f_addr = 27; f_data = 32'hc3a540b8; f_strb = 15; end
            8'd20: begin kind = K_HW; f_addr = 56; f_data = 32'h40000000; f_strb = 15; end
            8'd21: begin kind = K_HW; f_addr = 57; f_data = 32'h3f400000; f_strb = 15; end
            8'd22: begin kind = K_HW; f_addr = 58; f_data = 32'hc3a5403c; f_strb = 15; end
            8'd23: begin kind = K_HW; f_addr = 59; f_data = 32'hc3a53830; f_strb = 15; end
            8'd24: begin kind = K_HW; f_addr = 60; f_data = 32'h3f000000; f_strb = 15; end
            8'd25: begin kind = K_HW; f_addr = 61; f_data = 32'hc0400000; f_strb = 15; end
            8'd26: begin kind = K_HW; f_addr = 62; f_data = 32'hc3a54444; f_strb = 15; end
            8'd27: begin kind = K_HW; f_addr = 63; f_data = 32'hc3a528b8; f_strb = 15; end
            8'd28: begin kind = K_HW; f_addr = 32; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd29: begin kind = K_HW; f_addr = 33; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd30: begin kind = K_HW; f_addr = 34; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd31: begin kind = K_HW; f_addr = 35; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd32: begin kind = K_HW; f_addr = 36; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd33: begin kind = K_HW; f_addr = 37; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd34: begin kind = K_HW; f_addr = 44; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd35: begin kind = K_HW; f_addr = 45; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd36: begin kind = K_HW; f_addr = 46; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd37: begin kind = K_HW; f_addr = 47; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd38: begin kind = K_HW; f_addr = 48; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd39: begin kind = K_HW; f_addr = 49; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd40: begin kind = K_HW; f_addr = 50; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd41: begin kind = K_HW; f_addr = 51; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd42: begin kind = K_HW; f_addr = 52; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd43: begin kind = K_HW; f_addr = 53; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd44: begin kind = K_HW; f_addr = 54; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd45: begin kind = K_HR; f_addr = 8; f_n = 0; f_exp = 32'h40000000; end
            8'd46: begin kind = K_HR; f_addr = 11; f_n = 4; f_exp = 32'hc3a53830; end
            8'd47: begin kind = K_HW; f_addr = 40; f_data = 32'haabbccdd; f_strb = 15; end
            8'd48: begin kind = K_HW; f_addr = 40; f_data = 32'h11223344; f_strb = 5; end
            8'd49: begin kind = K_HR; f_addr = 40; f_n = 3; f_exp = 32'haa22cc44; end
            8'd50: begin kind = K_HW; f_addr = 40; f_data = 32'hffffffff; f_strb = 0; end
            8'd51: begin kind = K_HR; f_addr = 40; f_n = 0; f_exp = 32'haa22cc44; end
            8'd52: begin kind = K_HW; f_addr = 40; f_data = 32'h99887766; f_strb = 10; end
            8'd53: begin kind = K_HR; f_addr = 40; f_n = 2; f_exp = 32'h99227744; end
            8'd54: begin kind = K_HW; f_addr = 41; f_data = 32'h01020304; f_strb = 15; end
            8'd55: begin kind = K_HW; f_addr = 41; f_data = 32'hee000000; f_strb = 8; end
            8'd56: begin kind = K_HR; f_addr = 41; f_n = 0; f_exp = 32'hee020304; end
            8'd57: begin kind = K_CMD; f_src = 8; f_dst = 32; f_grp = 2; f_afmt = 0; f_bfmt = 0; f_err = 0; f_t = 0; end
            8'd58: begin kind = K_HR; f_addr = 16; f_n = 0; f_exp = 32'h3f800000; end
            8'd59: begin kind = K_HR; f_addr = 17; f_n = 2; f_exp = 32'h3f800000; end
            8'd60: begin kind = K_HR; f_addr = 18; f_n = 0; f_exp = 32'hc3a54042; end
            8'd61: begin kind = K_HR; f_addr = 19; f_n = 0; f_exp = 32'hc3a53cb8; end
            8'd62: begin kind = K_WAITR; f_t = 0; end
            8'd63: begin kind = K_HR; f_addr = 32; f_n = 0; f_exp = 32'hc0fc0000; end
            8'd64: begin kind = K_HR; f_addr = 32; f_n = 3; f_exp = 32'hc0fc0000; end
            8'd65: begin kind = K_CMD; f_src = 16; f_dst = 33; f_grp = 1; f_afmt = 1; f_bfmt = 0; f_err = 0; f_t = 1; end
            8'd66: begin kind = K_WAITR; f_t = 1; end
            8'd67: begin kind = K_HR; f_addr = 33; f_n = 0; f_exp = 32'h40a80000; end
            8'd68: begin kind = K_CMD; f_src = 20; f_dst = 34; f_grp = 1; f_afmt = 0; f_bfmt = 1; f_err = 0; f_t = 2; end
            8'd69: begin kind = K_WAITR; f_t = 2; end
            8'd70: begin kind = K_HR; f_addr = 34; f_n = 0; f_exp = 32'h40b00000; end
            8'd71: begin kind = K_CMD; f_src = 24; f_dst = 35; f_grp = 1; f_afmt = 1; f_bfmt = 1; f_err = 0; f_t = 3; end
            8'd72: begin kind = K_WAITR; f_t = 3; end
            8'd73: begin kind = K_HR; f_addr = 35; f_n = 0; f_exp = 32'h41000000; end
            8'd74: begin kind = K_WAITS; f_t = 0; end
            8'd75: begin kind = K_HR; f_addr = 8; f_n = 0; f_exp = 32'h40000000; end
            8'd76: begin kind = K_HR; f_addr = 14; f_n = 0; f_exp = 32'hc3a54444; end
            8'd77: begin kind = K_HR; f_addr = 15; f_n = 0; f_exp = 32'hc3a528b8; end
            8'd78: begin kind = K_HW; f_addr = 38; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd79: begin kind = K_CMD; f_src = 8; f_dst = 38; f_grp = 2; f_afmt = 0; f_bfmt = 0; f_err = 0; f_t = 8; end
            8'd80: begin kind = K_PWAIT; f_addr = 38; f_t = 8; f_n = 0; f_exp = 32'hc0fc0000; end
            8'd81: begin kind = K_HW; f_addr = 38; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd82: begin kind = K_CMD; f_src = 8; f_dst = 38; f_grp = 2; f_afmt = 0; f_bfmt = 0; f_err = 0; f_t = 8; end
            8'd83: begin kind = K_PWAIT; f_addr = 38; f_t = 8; f_n = 1; f_exp = 32'hc0fc0000; end
            8'd84: begin kind = K_HW; f_addr = 38; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd85: begin kind = K_CMD; f_src = 8; f_dst = 38; f_grp = 2; f_afmt = 0; f_bfmt = 0; f_err = 0; f_t = 8; end
            8'd86: begin kind = K_PWAIT; f_addr = 38; f_t = 8; f_n = 2; f_exp = 32'hc0fc0000; end
            8'd87: begin kind = K_HW; f_addr = 38; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd88: begin kind = K_CMD; f_src = 8; f_dst = 38; f_grp = 2; f_afmt = 0; f_bfmt = 0; f_err = 0; f_t = 8; end
            8'd89: begin kind = K_PWAIT; f_addr = 38; f_t = 8; f_n = 3; f_exp = 32'hc0fc0000; end
            8'd90: begin kind = K_HW; f_addr = 38; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd91: begin kind = K_CMD; f_src = 8; f_dst = 38; f_grp = 2; f_afmt = 0; f_bfmt = 0; f_err = 0; f_t = 8; end
            8'd92: begin kind = K_PWAIT; f_addr = 38; f_t = 8; f_n = 4; f_exp = 32'hc0fc0000; end
            8'd93: begin kind = K_HW; f_addr = 38; f_data = 32'hdeadbeef; f_strb = 15; end
            8'd94: begin kind = K_CMD; f_src = 8; f_dst = 38; f_grp = 2; f_afmt = 0; f_bfmt = 0; f_err = 0; f_t = 8; end
            8'd95: begin kind = K_PWAIT; f_addr = 38; f_t = 8; f_n = 5; f_exp = 32'hc0fc0000; end
            8'd96: begin kind = K_CMD; f_src = 8; f_dst = 53; f_grp = 0; f_afmt = 0; f_bfmt = 0; f_err = 1; f_t = 4; end
            8'd97: begin kind = K_WAITS; f_t = 4; end
            8'd98: begin kind = K_CMD; f_src = 60; f_dst = 53; f_grp = 2; f_afmt = 0; f_bfmt = 0; f_err = 1; f_t = 4; end
            8'd99: begin kind = K_WAITS; f_t = 4; end
            8'd100: begin kind = K_CMD; f_src = 62; f_dst = 53; f_grp = 1; f_afmt = 0; f_bfmt = 0; f_err = 1; f_t = 4; end
            8'd101: begin kind = K_WAITS; f_t = 4; end
            8'd102: begin kind = K_CMD; f_src = 0; f_dst = 53; f_grp = 63; f_afmt = 0; f_bfmt = 0; f_err = 1; f_t = 4; end
            8'd103: begin kind = K_WAITS; f_t = 4; end
            8'd104: begin kind = K_CMD; f_src = 60; f_dst = 53; f_grp = 63; f_afmt = 0; f_bfmt = 0; f_err = 1; f_t = 4; end
            8'd105: begin kind = K_WAITS; f_t = 4; end
            8'd106: begin kind = K_CMD; f_src = 63; f_dst = 53; f_grp = 63; f_afmt = 0; f_bfmt = 0; f_err = 1; f_t = 4; end
            8'd107: begin kind = K_WAITS; f_t = 4; end
            8'd108: begin kind = K_IDLE; f_n = 40; f_flag = 0; end
            8'd109: begin kind = K_HR; f_addr = 53; f_n = 0; f_exp = 32'hdeadbeef; end
            8'd110: begin kind = K_CMD; f_src = 56; f_dst = 52; f_grp = 2; f_afmt = 0; f_bfmt = 0; f_err = 0; f_t = 5; end
            8'd111: begin kind = K_WAITR; f_t = 5; end
            8'd112: begin kind = K_HR; f_addr = 52; f_n = 0; f_exp = 32'hc0fc0000; end
            8'd113: begin kind = K_CMD; f_src = 60; f_dst = 54; f_grp = 1; f_afmt = 0; f_bfmt = 0; f_err = 0; f_t = 5; end
            8'd114: begin kind = K_WAITR; f_t = 5; end
            8'd115: begin kind = K_HR; f_addr = 54; f_n = 0; f_exp = 32'hc1520000; end
            8'd116: begin kind = K_HRH; f_addr = 8; end
            8'd117: begin kind = K_RST; f_n = 2; end
            8'd118: begin kind = K_IDLE; f_n = 6; f_flag = 1; end
            8'd119: begin kind = K_HR; f_addr = 8; f_n = 0; f_exp = 32'h40000000; end
            8'd120: begin kind = K_HR; f_addr = 32; f_n = 0; f_exp = 32'hc0fc0000; end
            8'd121: begin kind = K_CMD; f_src = 8; f_dst = 36; f_grp = 2; f_afmt = 0; f_bfmt = 0; f_err = 0; f_t = 6; end
            8'd122: begin kind = K_RST; f_n = 2; end
            8'd123: begin kind = K_WAITS; f_t = 6; end
            8'd124: begin kind = K_IDLE; f_n = 120; f_flag = 1; end
            8'd125: begin kind = K_HR; f_addr = 36; f_n = 0; f_exp = 32'hdeadbeef; end
            8'd126: begin kind = K_CMD; f_src = 8; f_dst = 37; f_grp = 2; f_afmt = 0; f_bfmt = 0; f_err = 0; f_t = 7; end
            8'd127: begin kind = K_WAITR; f_t = 7; end
            8'd128: begin kind = K_HR; f_addr = 37; f_n = 0; f_exp = 32'hc0fc0000; end
            8'd129: begin kind = K_BURST;  end
            8'd130: begin kind = K_HR; f_addr = 44; f_n = 0; f_exp = 32'hc0fc0000; end
            8'd131: begin kind = K_HR; f_addr = 45; f_n = 0; f_exp = 32'hc0fc0000; end
            8'd132: begin kind = K_HR; f_addr = 46; f_n = 0; f_exp = 32'hc0fc0000; end
            8'd133: begin kind = K_HR; f_addr = 47; f_n = 0; f_exp = 32'hc0fc0000; end
            8'd134: begin kind = K_HR; f_addr = 48; f_n = 0; f_exp = 32'hc0fc0000; end
            8'd135: begin kind = K_HR; f_addr = 49; f_n = 0; f_exp = 32'hc0fc0000; end
            8'd136: begin kind = K_HR; f_addr = 50; f_n = 0; f_exp = 32'hc0fc0000; end
            8'd137: begin kind = K_HR; f_addr = 51; f_n = 0; f_exp = 32'hc0fc0000; end
            8'd138: begin kind = K_DONE;  end
            default: kind = K_DONE;
        endcase
    end

    // ---------------- burst driver state ----------------
    reg [3:0] issued, waited;
    reg [7:0] burst_stall;
    reg stall_seen;
    wire burst = kind == K_BURST;
    wire burst_go = burst_stall >= 8'd48 || issued == 4'd8;
    wire burst_done = waited == 4'd8;

    // ---------------- DUT ----------------
    wire dut_rst = rst || (initialized && kind == K_RST);
    wire host_ready, host_resp_valid, cmd_ready, cmd_error, wait_ready, wait_stale;
    wire [31:0] host_rdata;
    wire [4:0] cmd_token;

    wire host_op = kind == K_HW || kind == K_HR || kind == K_HRH;
    wire pwait = kind == K_PWAIT;   // wait on a token while polling the destination word
    wire host_valid = initialized && !phase && (host_op || (pwait && gap_cnt >= f_n));
    wire host_write = kind == K_HW;
    wire [31:0] host_wdata = f_data;
    wire [3:0] host_wstrb = f_strb;
    wire host_resp_ready = !(kind == K_HRH || kind == K_RST) &&
        (kind != K_HR || f_n == 0 || (phase && stall_cnt >= f_n));

    wire cmd_op = kind == K_CMD;
    wire cmd_valid = initialized && (cmd_op || (burst && issued < 4'd8));
    wire [5:0] cmd_src = burst ? 6'd8 : f_src;
    wire [5:0] cmd_dst = burst ? 6'd44 + {2'b0, issued} : f_dst;
    wire [5:0] cmd_groups = burst ? 6'd2 : f_grp;
    wire cmd_a_e5m2 = !burst && f_afmt;
    wire cmd_b_e5m2 = !burst && f_bfmt;

    reg [4:0] tok [0:15];
    reg [15:0] outstanding;
    wire [3:0] burst_wait_idx = 4'd8 + waited;
    wire wait_op = kind == K_WAITR || kind == K_WAITS || (pwait && !wait_seen);
    wire wait_valid = initialized && (wait_op || (burst && burst_go && waited < issued));
    wire [4:0] wait_token = burst ? tok[burst_wait_idx] : tok[f_t];

    mercury_fpga_cluster #(.ADDR_BITS(ADDR_BITS), .BANKS(4), .GROUP_TERMS(2)) dut (
        .clk(clk), .rst(dut_rst),
        .host_valid(host_valid), .host_ready(host_ready), .host_write(host_write),
        .host_addr(f_addr), .host_wdata(host_wdata), .host_wstrb(host_wstrb),
        .host_resp_valid(host_resp_valid), .host_resp_ready(host_resp_ready), .host_rdata(host_rdata),
        .cmd_valid(cmd_valid), .cmd_ready(cmd_ready), .cmd_error(cmd_error),
        .cmd_src(cmd_src), .cmd_dst(cmd_dst), .cmd_groups(cmd_groups),
        .cmd_a_e5m2(cmd_a_e5m2), .cmd_b_e5m2(cmd_b_e5m2), .cmd_token(cmd_token),
        .wait_valid(wait_valid), .wait_token(wait_token), .wait_ready(wait_ready), .wait_stale(wait_stale)
    );

    wire host_hs = host_valid && host_ready;
    wire cmd_hs = cmd_valid && cmd_ready;
    wire resp_hs = host_resp_valid && host_resp_ready;
    wire read_req_hs = host_hs && !host_write;
    wire burst_wait_hs = burst && wait_valid && wait_ready;
    wire [3:0] cmd_slot = burst ? 4'd8 + issued : f_t;

    // ---------------- sequencing ----------------
    reg advance;
    always @* begin
        advance = 0;
        case (kind)
            K_HW: advance = host_hs;
            K_HR: advance = phase && resp_hs;
            K_HRH: advance = phase && host_resp_valid;
            K_CMD: advance = cmd_hs;
            K_WAITR: advance = wait_valid && wait_ready;
            K_PWAIT: advance = phase && resp_hs && req_late;
            K_WAITS: advance = wait_valid && wait_stale;
            K_RST: advance = cnt + 1 >= f_n;
            K_IDLE: advance = cnt + 1 >= f_n;
            K_BURST: advance = burst_done;
            default: advance = 0;
        endcase
    end

    always @(posedge clk) begin
        if (rst) begin
            initialized <= 1;
            pc <= 0; cycle <= 0; op_cycles <= 0; cnt <= 0; phase <= 0; stall_cnt <= 0; gap_cnt <= 0; wait_seen <= 0; req_late <= 0;
            issued <= 0; waited <= 0; burst_stall <= 0; stall_seen <= 0; outstanding <= 0;
        end else begin
            if (cycle != 12'hfff) cycle <= cycle + 1'b1;
            op_cycles <= advance ? 12'd0 : op_cycles + 1'b1;
            if (cmd_hs) begin
                tok[cmd_slot] <= cmd_token;
                outstanding[cmd_slot] <= !cmd_error;
            end
            if (wait_valid && wait_ready) outstanding[burst ? burst_wait_idx : f_t] <= 0;
            if (kind == K_RST) outstanding <= 0;
            if (burst) begin
                if (cmd_hs) begin issued <= issued + 1'b1; burst_stall <= 0; end
                else if (cmd_valid) begin
                    burst_stall <= burst_stall == 8'hff ? burst_stall : burst_stall + 1'b1;
                    if (burst_stall >= 8'd48) stall_seen <= 1;
                end
                if (burst_wait_hs) waited <= waited + 1'b1;
            end
            if (pwait) begin
                if (wait_valid && wait_ready) wait_seen <= 1;
                if (!phase && read_req_hs) req_late <= wait_seen || (wait_valid && wait_ready);
                if (!phase && !host_hs && gap_cnt < f_n) gap_cnt <= gap_cnt + 1'b1;
                if (phase && resp_hs) gap_cnt <= 0;
                if (phase && resp_hs && !req_late) phase <= 0;
            end
            if (kind == K_HR || kind == K_HRH || pwait) begin
                if (!phase && read_req_hs) phase <= 1;
                if (phase && host_resp_valid) stall_cnt <= stall_cnt + 1'b1;
            end
            if (advance) begin
                pc <= pc + 1'b1; phase <= 0; cnt <= 0; stall_cnt <= 0; op_cycles <= 0; gap_cnt <= 0; wait_seen <= 0; req_late <= 0;
                issued <= 0; waited <= 0; burst_stall <= 0;
            end else if (kind == K_RST || kind == K_IDLE) cnt <= cnt + 1'b1;
        end
    end

    // ---------------- independent host-side scoreboard ----------------
    reg pending_read;           // the script keeps one read outstanding at a time
    reg prev_hold, prev_rst;
    reg [31:0] prev_rdata;
    always @(posedge clk) begin
        if (rst) begin
            pending_read <= 0; prev_hold <= 0; prev_rst <= 1;
        end else begin
            prev_rst <= dut_rst;
            prev_hold <= host_resp_valid && !host_resp_ready;
            prev_rdata <= host_rdata;
            if (dut_rst) pending_read <= 0;
            else if (read_req_hs) pending_read <= 1;
            else if (resp_hs) pending_read <= 0;
        end
    end

    integer j;
    `CHECK_BLOCK begin
        if (initialized && !rst) begin
            // Reads: a response needs a request; held responses are stable; data matches the model.
            if (!dut_rst && host_resp_valid) `CHECK(pending_read);
            if (!dut_rst && !prev_rst && prev_hold) begin
                `CHECK(host_resp_valid);
                `CHECK(host_rdata == prev_rdata);
            end
            if (kind == K_HR && resp_hs) `CHECK(host_rdata == f_exp);
            // A read granted in or after the cycle the wait succeeds must see the result.
            if (pwait && resp_hs && req_late) `CHECK(host_rdata == f_exp);
            if (pwait) `CHECK(!wait_stale);
            if (kind == K_IDLE && f_flag) `CHECK(!host_resp_valid);
            // Commands: errors only at the handshake, exactly when expected; tokens are unique.
            if (!dut_rst && cmd_error) `CHECK(cmd_valid && cmd_ready);
            if (cmd_op && cmd_hs) `CHECK(cmd_error == f_err);
            if (burst && cmd_hs) `CHECK(!cmd_error);
            if (cmd_hs && !cmd_error)
                for (j = 0; j < 16; j = j + 1)
                    if (outstanding[j] && j != cmd_slot) `CHECK(cmd_token != tok[j]);
            // Waits: ready and stale are exclusive; a pending token is neither.
            if (!dut_rst && wait_valid) `CHECK(!(wait_ready && wait_stale));
            if (kind == K_WAITR) `CHECK(!wait_stale);
            if (kind == K_WAITS) `CHECK(!wait_ready);
            if (burst && wait_valid) `CHECK(!wait_stale);
            // Progress.
            if (kind != K_DONE) `CHECK(op_cycles < 12'd600);
            if (cycle == LAST[11:0]) `CHECK(kind == K_DONE);
        end
    end

`ifdef FPGA_CLUSTER_SIM
    reg done_printed = 0;
    always @(negedge clk) if (initialized && !rst && kind == K_DONE && !done_printed) begin
        done_printed <= 1;
        $display("script complete at cycle %0d (burst stalled=%0d)", cycle, stall_seen);
    end
`endif
endmodule

`ifdef FPGA_CLUSTER_SIM
module fpga_cluster_sim_top;
    reg clk = 0, rst = 1;
    fpga_cluster_tb tb (.clk(clk), .rst(rst));
    always #5 clk = ~clk;
    initial begin
        repeat (2) @(posedge clk);
        #1 rst = 0;
        repeat (tb.LAST + 5) @(posedge clk);
        if (tb.errors != 0 || tb.kind != tb.K_DONE) begin
            $display("FAIL: %0d check failures, script %0s", tb.errors, tb.kind == tb.K_DONE ? "complete" : "INCOMPLETE");
            $fatal(1);
        end
        $display("PASS fpga_cluster_tb");
        $finish;
    end
endmodule
`endif
