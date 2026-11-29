// Power-on smoke test with a dedicated cluster and no host connection.
// Apply synchronous reset, then observe the latched done/pass outputs.
module mercury_fpga_cluster_board_test (
    input wire clk,
    input wire rst,
    output reg done,
    output reg pass
);
    localparam [13:0] RESULT_ADDR = 14'd511;
    localparam [8:0] INPUT_WORDS = 9'd260;
    localparam [31:0] EXPECTED = 32'h4300_0000;  // 256 - 128 = 128.
    typedef enum logic [2:0] {LOAD, START, WAIT_TOKEN, READ_RESULT, CHECK_RESULT} state_type;
    state_type state;
    reg [8:0] word_index;
    reg [11:0] elapsed;
    reg [4:0] token;
    wire loading = state == LOAD;
    wire host_ready, host_resp_valid, cmd_ready, cmd_error, wait_ready, wait_stale;
    wire [31:0] host_rdata;
    wire [4:0] cmd_token;
    reg [31:0] load_word;

    always @* begin
        // Group 0: E4M3FN +1 times E5M2 +2, with 0.5 and 2.0 scales.
        // Group 1: E4M3FN -1 times E5M2 +0.5, with 4.0 and 0.5 scales.
        case (word_index)
            9'd0: load_word = 32'h3f00_0000;
            9'd1: load_word = 32'h4000_0000;
            9'd130: load_word = 32'h4080_0000;
            9'd131: load_word = 32'h3f00_0000;
            INPUT_WORDS: load_word = 32'hdead_beef;
            default: load_word = word_index < 130 ? 32'h0000_4038 : 32'h0000_38b8;
        endcase
    end

    mercury_fpga_cluster cluster (
        .clk(clk), .rst(rst),
        .host_valid(!done && (loading || state == READ_RESULT)), .host_ready(host_ready),
        .host_write(loading), .host_addr(loading && word_index != INPUT_WORDS ? {5'b0, word_index} : RESULT_ADDR),
        .host_wdata(load_word), .host_wstrb(4'b1111),
        .host_resp_valid(host_resp_valid), .host_resp_ready(!done && state == CHECK_RESULT),
        .host_rdata(host_rdata),
        .cmd_valid(!done && state == START), .cmd_ready(cmd_ready), .cmd_error(cmd_error),
        .cmd_src(14'd0), .cmd_dst(RESULT_ADDR), .cmd_groups(14'd2),
        .cmd_a_e5m2(1'b0), .cmd_b_e5m2(1'b1), .cmd_token(cmd_token),
        .wait_valid(!done && state == WAIT_TOKEN), .wait_token(token),
        .wait_ready(wait_ready), .wait_stale(wait_stale)
    );

    always @(posedge clk) begin
        if (rst) begin
            state <= LOAD;
            word_index <= 0;
            elapsed <= 0;
            token <= 0;
            done <= 0;
            pass <= 0;
        end else if (!done) begin
            elapsed <= elapsed + 1'b1;
            if ((&elapsed) || cmd_error || wait_stale) begin
                done <= 1;
            end else begin
                case (state)
                    LOAD: if (host_ready) begin
                        if (word_index == INPUT_WORDS)
                            state <= START;
                        else
                            word_index <= word_index + 1'b1;
                    end
                    START: if (cmd_ready) begin
                        token <= cmd_token;
                        state <= WAIT_TOKEN;
                    end
                    WAIT_TOKEN: if (wait_ready) state <= READ_RESULT;
                    READ_RESULT: if (host_ready) state <= CHECK_RESULT;
                    CHECK_RESULT: if (host_resp_valid) begin
                        done <= 1;
                        pass <= host_rdata === EXPECTED;
                    end
                    default: done <= 1;
                endcase
            end
        end
    end
endmodule
