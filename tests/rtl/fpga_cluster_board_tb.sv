`timescale 1ns/1ps

module fpga_cluster_board_tb;
    reg clk = 0, rst = 1;
    wire done, pass;
    reg destination_written;
    always #1 clk = ~clk;
    mercury_fpga_cluster_board_test dut (.*);

    // Monitor SRAM acceptance independently of the token completion wiring.
    always @(posedge clk) begin
        if (rst)
            destination_written <= 0;
        else begin
            if (dut.wait_ready && !destination_written)
                $fatal(1, "The completion token became ready before the destination write");
            if (dut.cluster.memory.req_write[1] && dut.cluster.memory.req_grant[1])
                destination_written <= 1;
        end
    end

    task automatic restart;
        rst = 1;
        repeat (2) @(negedge clk);
        if ({done, pass} !== 0)
            $fatal(1, "Reset did not clear the board result");
        rst = 0;
    endtask

    task automatic expect_result(input expected, input integer budget);
        integer cycles;
        cycles = 0;
        while (!done && cycles < budget) begin
            @(negedge clk);
            cycles++;
        end
        if (done !== 1 || pass !== expected)
            $fatal(1, "Expected pass=%b, observed done=%b pass=%b after %0d cycles",
                   expected, done, pass, cycles);
        $display("Board self-test: done=%b pass=%b after %0d cycles", done, pass, cycles);
        repeat (3) @(negedge clk);
        if (done !== 1 || pass !== expected)
            $fatal(1, "Board result changed without reset");
    endtask

    initial begin
        restart();
        repeat (300) @(negedge clk);
        if (done)
            $fatal(1, "Board test should still be active before restart");
        restart();
        expect_result(1, 3000);

        restart();
        force dut.host_rdata = 32'hdead_beef;
        expect_result(0, 3000);
        release dut.host_rdata;

        restart();
        force dut.host_ready = 0;
        expect_result(0, 4096);
        release dut.host_ready;
        $finish;
    end
endmodule
