# Run tmv test vectors on the card, from System Console (see bs_tmv.sh):
#   system-console -cli -disable_readline --script=tmv_card.tcl CMDFILE OUTFILE
# CMDFILE (from cardtest.py make): "w ADDR V V ..." writes words from byte ADDR on;
# "run TOKEN PASS" sets cap_row = PASS, starts, waits, and appends the counters and every
# unit's capture/hash block to OUTFILE as "P TOKEN PASS CYCLES PASSES word word ...".
if {[info commands exit] eq ""} {
    proc exit {{code 0}} { puts "exit status $code"; flush stdout; error "exit $code" }
}
lassign $argv CMD OUT
set m ""
foreach p [get_service_paths master] {
    if {[catch {set c [claim_service master $p tmvcard]}]} continue
    if {![catch {set v [master_read_32 $c 0 1]}] && [expr {$v}] == 0xAA7E0001} { set m $c ; break }
    close_service master $c
}
if {$m eq ""} { puts "ERROR: no JTAG master reaching tmv_host (ID 0xAA7E0001); is the image loaded?"; exit 1 }
proc rd {a} { global m; return [expr {[master_read_32 $m $a 1]}] }
set lnk [rd 0x18]
puts [format "tmv_host: UNITS %d DEPTH %d  link1 %04x flags %04x" [rd 0x10] [rd 0x14] [expr {$lnk & 0xffff}] [expr {($lnk >> 16) & 0xffff}]]
set G [expr {([rd 0x10] + 8) / 9}]
set fi [open $CMD r]; set fo [open $OUT w]
set t0 [clock milliseconds]; set nw 0; set nrun 0
while {[gets $fi line] >= 0} {
    set op [lindex $line 0]
    if {$op eq "w"} {
        master_write_32 $m [lindex $line 1] [lrange $line 2 end]
        incr nw [expr {[llength $line] - 2}]
    } elseif {$op eq "run"} {
        lassign $line - tok pass
        master_write_32 $m 0x58 $pass
        master_write_32 $m 0x40 1
        set tw [clock milliseconds]
        while {[rd 0x4] & 1} { if {[clock milliseconds] - $tw > 5000} { puts "ERROR: busy timeout"; exit 3 } }
        set row [list P $tok $pass [rd 0x8] [rd 0xc]]
        for {set g 0} {$g < $G} {incr g} {
            lappend row {*}[master_read_32 $m [expr {0x10000 + 512 * $g}] 72]
        }
        puts $fo $row
        incr nrun
    }
}
close $fo
puts [format "done: %d words written, %d runs, %.1f s" $nw $nrun [expr {([clock milliseconds] - $t0) / 1000.0}]]
