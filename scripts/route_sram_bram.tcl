# Out-of-context FPGA timing for the SRAM bridge or scalar compute cluster.
if {[llength $argv] < 3 || [llength $argv] > 4} {
    error "usage: vivado -mode batch -source scripts/route_sram_bram.tcl -tclargs PART PERIOD_NS NEW_OUTPUT_DIRECTORY ?TOP?"
}
lassign $argv part period output_dir top
set sources {mercury_sram_arbiter mercury_sram_payload mercury_sram_bram}
switch -- $top {
    "" - mercury_sram_bram { set top mercury_sram_bram }
    mercury_fpga_cluster - mercury_fpga_cluster_board_test {
        lappend sources mercury_dma_tokens mercury_fp8_product mercury_fp32_add_pipe mercury_fp32_fma_pipe mercury_fpga_cluster
        if {$top eq "mercury_fpga_cluster_board_test"} { lappend sources $top }
    }
    default { error "Supported tops: mercury_sram_bram, mercury_fpga_cluster, mercury_fpga_cluster_board_test" }
}
if {![regexp {^[0-9]+(\.[0-9]+)?$} $period] || $period <= 0} {
    error "PERIOD_NS must be a positive number such as 10.0"
}
set output_dir [file normalize $output_dir]
if {[file exists $output_dir]} {
    error "Output directory already exists: $output_dir"
}
if {[llength [get_parts -quiet $part]] != 1} {
    error "Specify exactly one installed FPGA part: $part"
}

file mkdir $output_dir
set root [file dirname [file dirname [file normalize [info script]]]]
foreach name $sources {
    read_verilog -sv [file join $root rtl $name.sv]
}
synth_design -top $top -part $part -mode out_of_context
create_clock -name mercury_clk -period $period [get_ports clk]
opt_design
place_design
route_design

report_utilization -file [file join $output_dir utilization.rpt]
report_route_status -file [file join $output_dir route-status.rpt]
report_timing_summary -delay_type min_max -report_unconstrained -file [file join $output_dir timing.rpt]
write_checkpoint [file join $output_dir routed.dcp]

set clock [get_clocks mercury_clk]
set failed 0
foreach delay_type {max min} label {setup hold} {
    set path [get_timing_paths -from $clock -to $clock -delay_type $delay_type -max_paths 1 -no_report_unconstrained]
    if {[llength $path] == 0} {
        error "No constrained internal $label path. See $output_dir/timing.rpt"
    }
    set slack [get_property SLACK $path]
    puts "$top internal $label slack: $slack ns"
    if {$slack < 0} { set failed 1 }
}
if {$failed} { error "$top internal timing failed. See $output_dir/timing.rpt" }
