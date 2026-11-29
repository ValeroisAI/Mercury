`timescale 1ns/1ps

module fpga_cluster_oracle_tb;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    reg host_valid = 0, host_write = 0, host_resp_ready = 0;
    reg [13:0] host_addr = 0;
    reg [31:0] host_wdata = 0;
    wire [3:0] host_wstrb = 4'b1111;
    wire host_ready, host_resp_valid;
    wire [31:0] host_rdata;
    reg cmd_valid = 0, cmd_a_e5m2 = 0, cmd_b_e5m2 = 0;
    reg [13:0] cmd_src = 0, cmd_dst = 0, cmd_groups = 0;
    wire cmd_ready, cmd_error;
    wire [4:0] cmd_token;
    reg wait_valid = 0;
    reg [4:0] wait_token = 0;
    wire wait_ready, wait_stale;

    mercury_fpga_cluster dut (.*);

    always @(posedge clk)
        if (!rst && (wait_stale || cmd_error))
            $fatal(1, "Unexpected wait or command error");

    task automatic host_store(input [13:0] address, input [31:0] word);
        host_addr = address;
        host_wdata = word;
        host_write = 1;
        host_valid = 1;
        do @(posedge clk); while (!host_ready);
        @(negedge clk);
        host_valid = 0;
    endtask

    task automatic run_dot(input [31:0] expected);
        cmd_valid = 1;
        do @(posedge clk); while (!cmd_ready);
        wait_token = cmd_token;
        @(negedge clk);
        cmd_valid = 0;
        wait_valid = 1;
        do @(posedge clk); while (!wait_ready);
        @(negedge clk);
        wait_valid = 0;

        host_addr = cmd_dst;
        host_write = 0;
        host_valid = 1;
        do @(posedge clk); while (!host_ready);
        @(negedge clk);
        host_valid = 0;
        host_resp_ready = 1;
        do @(posedge clk); while (!host_resp_valid);
        if (host_rdata !== expected)
            $fatal(1, "K=%0d formats=%b%b: expected=%h observed=%h",
                   128 * cmd_groups, cmd_a_e5m2, cmd_b_e5m2, expected, host_rdata);
        @(negedge clk);
        host_resp_ready = 0;
    endtask

    string vectors;
    integer stream, cases, pairs = 0;
    reg [31:0] expected, word;
    initial begin
        if (!$value$plusargs("vectors=%s", vectors))
            $fatal(1, "Pass +vectors=PATH for the generated oracle cases");
        stream = $fopen(vectors, "r");
        if (!stream || $fscanf(stream, "%d", cases) != 1 || cases <= 0)
            $fatal(1, "Could not read oracle cases from %s", vectors);
        repeat (2) @(negedge clk);
        rst = 0;
        for (integer case_index = 0; case_index < cases; case_index++) begin
            if ($fscanf(stream, "%d %d %d %d %d %h", cmd_src, cmd_dst, cmd_groups,
                        cmd_a_e5m2, cmd_b_e5m2, expected) != 6)
                $fatal(1, "Incomplete oracle case %0d", case_index);
            for (integer offset = 0; offset < 130 * cmd_groups; offset++) begin
                if ($fscanf(stream, "%h", word) != 1)
                    $fatal(1, "Missing word %0d in oracle case %0d", offset, case_index);
                host_store(cmd_src + 14'(offset), word);
            end
            run_dot(expected);
            pairs += 128 * cmd_groups;
        end
        $fclose(stream);
        $display("PASS: %0d Python oracle dots, %0d FP8 input pairs", cases, pairs);
        $finish;
    end

    initial begin
        repeat (65536) @(negedge clk);
        $fatal(1, "Oracle simulation timed out");
    end
endmodule
