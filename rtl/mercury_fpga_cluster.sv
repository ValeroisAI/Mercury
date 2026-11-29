// Board-independent FPGA integration of one scalar FP8 dot engine, banked
// block RAM, and completion tokens. All ports share a synchronous clock.
module mercury_fpga_cluster #(
    parameter integer ADDR_BITS = 14,
    parameter integer BANKS = 4,
    parameter integer GROUP_TERMS = 128
) (
    input wire clk,
    input wire rst,
    input wire host_valid,
    output wire host_ready,
    input wire host_write,
    input wire [ADDR_BITS-1:0] host_addr,
    input wire [31:0] host_wdata,
    input wire [3:0] host_wstrb,
    output wire host_resp_valid,
    input wire host_resp_ready,
    output wire [31:0] host_rdata,
    input wire cmd_valid,
    output wire cmd_ready,
    output wire cmd_error,
    input wire [ADDR_BITS-1:0] cmd_src,
    input wire [ADDR_BITS-1:0] cmd_dst,
    input wire [ADDR_BITS-1:0] cmd_groups,
    input wire cmd_a_e5m2,
    input wire cmd_b_e5m2,
    output wire [4:0] cmd_token,
    input wire wait_valid,
    input wire [4:0] wait_token,
    output wire wait_ready,
    output wire wait_stale
);
    // ADDR_BITS exceeds log2(BANKS), BANKS is a power of two >= 2, and
    // GROUP_TERMS is positive. Each record contains two scale words and
    // GROUP_TERMS words with packed FP8 pairs in their low sixteen bits.
    localparam integer GROUP_WORDS = GROUP_TERMS + 2;
    localparam integer TERM_BITS = GROUP_TERMS > 1 ? $clog2(GROUP_TERMS) : 1;
    localparam integer SPAN_BITS = ADDR_BITS + $clog2(GROUP_WORDS) + 1;
    localparam [SPAN_BITS-1:0] MEMORY_WORDS = SPAN_BITS'(1) << ADDR_BITS;

    typedef enum logic [3:0] {
        IDLE, READ_SCALE_A, READ_SCALE_B, MULTIPLY_SCALES, WAIT_SCALE,
        READ_TERM, ADD_TERM, WAIT_SUM, ACCUMULATE_GROUP, WAIT_GROUP, STORE_RESULT
    } state_type;
    state_type state;
    reg [ADDR_BITS-1:0] read_addr, result_addr, groups_left;
    reg [TERM_BITS-1:0] term_index;
    reg read_pending;
    reg a_e5m2, b_e5m2;
    reg [31:0] scale_a, scale_b, scale_product;
    reg [31:0] term_product, group_sum, result;
    reg [4:0] active_token;

    wire [SPAN_BITS-1:0] source_end =
        SPAN_BITS'(cmd_src) + SPAN_BITS'(cmd_groups) * SPAN_BITS'(GROUP_WORDS);
    wire valid_span = cmd_groups != 0 && source_end <= MEMORY_WORDS;
    wire token_available;
    wire start_command = cmd_valid && cmd_ready && valid_span;
    assign cmd_ready = !rst && state == IDLE && (!valid_span || token_available);
    assign cmd_error = cmd_valid && cmd_ready && !valid_span;

    wire [1:0] requests_granted, responses_valid;
    wire [63:0] responses_data;
    wire reading = state == READ_SCALE_A || state == READ_SCALE_B || state == READ_TERM;
    wire last_term = term_index == TERM_BITS'(GROUP_TERMS - 1);
    // Fetch the next term while the adder processes the current term.
    wire prefetch = !last_term && (state == ADD_TERM || state == WAIT_SUM);
    wire storing = state == STORE_RESULT;
    wire [31:0] read_word = responses_data[63:32];
    wire sum_valid, fma_valid;
    wire retire_term = state == WAIT_SUM && sum_valid && !last_term;
    wire read_ready = reading || retire_term;
    wire take_read = responses_valid[1] && read_ready;
    wire take_term = take_read && (state == READ_TERM || retire_term);
    wire result_committed = storing && requests_granted[1];

    assign host_ready = requests_granted[0];
    assign host_resp_valid = responses_valid[0];
    assign host_rdata = responses_data[31:0];

    mercury_sram_bram #(
        .REQUESTERS(2), .BANKS(BANKS), .ROW_BITS(ADDR_BITS - $clog2(BANKS)),
        .DATA_BITS(32)
    ) memory (
        .clk(clk), .rst(rst),
        .req_valid({storing || ((reading || prefetch) && !read_pending), host_valid}),
        .req_write({storing, host_write}),
        .req_line({storing ? result_addr : read_addr, host_addr}),
        .req_wdata({result, host_wdata}), .req_wstrb({4'b1111, host_wstrb}),
        .req_grant(requests_granted), .resp_valid(responses_valid),
        .resp_rdata(responses_data), .resp_ready({read_ready, host_resp_ready})
    );

    wire [31:0] decoded_product, next_sum, fma_result;
    wire multiplying_scales = state == MULTIPLY_SCALES;
    // Matching-sign zero makes the FMA a single-rounded multiply, including
    // signed zero. Reuse the same pipeline for the group boundary operation.
    wire [31:0] signed_zero = {scale_a[31] ^ scale_b[31], 31'b0};
    mercury_fp8_product decode_product (
        read_word[7:0], read_word[15:8], a_e5m2, b_e5m2, decoded_product
    );
    mercury_fp32_add_pipe add_term (
        .clk(clk), .rst(rst), .in_valid(state == ADD_TERM),
        .a(group_sum), .b(term_product), .out_valid(sum_valid), .y(next_sum)
    );
    mercury_fp32_fma_pipe scale_or_accumulate (
        .clk(clk), .rst(rst), .in_valid(multiplying_scales || state == ACCUMULATE_GROUP),
        .a(multiplying_scales ? scale_a : group_sum),
        .b(multiplying_scales ? scale_b : scale_product),
        .c(multiplying_scales ? signed_zero : result),
        .out_valid(fma_valid), .y(fma_result)
    );

    mercury_dma_tokens tokens (
        .clk(clk), .rst(rst), .issue_valid(start_command),
        .issue_ready(token_available), .issue_token(cmd_token),
        .complete_valid(result_committed), .complete_token(active_token), .complete_accepted(),
        .wait_valid(wait_valid), .wait_token(wait_token), .wait_ready(wait_ready), .wait_stale(wait_stale)
    );

    always @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            read_addr <= 0;
            result_addr <= 0;
            groups_left <= 0;
            term_index <= 0;
            read_pending <= 0;
            a_e5m2 <= 0;
            b_e5m2 <= 0;
            scale_a <= 0;
            scale_b <= 0;
            scale_product <= 0;
            term_product <= 0;
            group_sum <= 0;
            result <= 0;
            active_token <= 0;
        end else begin
            if (!storing && requests_granted[1])
                read_pending <= 1;
            if (take_read) begin
                read_pending <= 0;
                read_addr <= read_addr + 1'b1;
            end
            if (take_term)
                term_product <= decoded_product;

            case (state)
                IDLE: if (start_command) begin
                    read_addr <= cmd_src;
                    result_addr <= cmd_dst;
                    groups_left <= cmd_groups;
                    a_e5m2 <= cmd_a_e5m2;
                    b_e5m2 <= cmd_b_e5m2;
                    active_token <= cmd_token;
                    result <= 0;
                    state <= READ_SCALE_A;
                end
                READ_SCALE_A: if (take_read) begin
                    scale_a <= read_word;
                    state <= READ_SCALE_B;
                end
                READ_SCALE_B: if (take_read) begin
                    scale_b <= read_word;
                    state <= MULTIPLY_SCALES;
                end
                MULTIPLY_SCALES: state <= WAIT_SCALE;
                WAIT_SCALE: if (fma_valid) begin
                    scale_product <= fma_result;
                    group_sum <= 0;
                    term_index <= 0;
                    state <= READ_TERM;
                end
                READ_TERM: if (take_term)
                    state <= ADD_TERM;
                ADD_TERM: state <= WAIT_SUM;
                WAIT_SUM: if (sum_valid) begin
                    group_sum <= next_sum;
                    if (last_term)
                        state <= ACCUMULATE_GROUP;
                    else begin
                        term_index <= term_index + 1'b1;
                        if (take_term)
                            state <= ADD_TERM;
                        else
                            state <= READ_TERM;
                    end
                end
                ACCUMULATE_GROUP: state <= WAIT_GROUP;
                WAIT_GROUP: if (fma_valid) begin
                    result <= fma_result;
                    groups_left <= groups_left - 1'b1;
                    if (groups_left == 1)
                        state <= STORE_RESULT;
                    else
                        state <= READ_SCALE_A;
                end
                STORE_RESULT: if (result_committed)
                    state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
