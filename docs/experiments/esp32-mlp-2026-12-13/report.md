# MLP forward-pass benchmark: esp32, run 20261213T085902Z

|  |  |
|---|---|
| board | esp32 |
| chip | ESP32-D0WD-V3-v3.1 |
| cpu | 240 MHz (240,000,000 Hz) |
| compiler | gcc-14.2.0 |
| flags | `-O2,__cplusplus=202002,fast_code=iram,libm=flash,divsf3=flash` |
| fixture hash | `0ae44000` |
| run id | 20261213T085902Z |
| profile | full |
| only isolation | False |
| sweep status | complete |
| git commit | 63ee2fbe306c (dirty) |
| headroom | 0.5 (max safe rate = headroom / p99.9 pass time) |
| device ram_cap | 110512 |

**Notes**

- fires counts only ISR fires inside the timed spans; duration_cycles is the sum of those spans, so expected fires = rate_hz * duration_cycles / cpu_hz.
- each disturbance ISR costs about 4 us beyond body_us on the ESP32 (timer dispatch, entry/exit).
- ESP32: the 1 kHz FreeRTOS tick interrupt runs on the bench core (core 1) in every run, including isolation.
- samples per config follow R13: clamp(floor(max_seconds_per_config / probe_p50), min_samples, samples), rounded down to a multiple of batch; the actual n is in runs[].
- e2e_us/kern_us = cycles / cpu_hz * 1e6.

## Isolation: time per pass

End-to-end (e2e) time of one forward pass, no disturbance interrupt. `n` is the number of timed passes. p99.9 needs n >= 1000 to mean anything: below that it is shown as `≈max` (and `max safe rate` is computed from the max). `kern p50` is the kernel alone, without input quantize / output dequantize (int8 only). `max safe rate` = headroom / p99.9 pass time; `std rate` is the highest of 100/200/500 Hz, 1/2/5/10/20/50 kHz not above it.

| H | act | kernel | placement | n | p50 us | p50 cycles | p99 us | p99.9 us | p99.9 cycles | max us | kern p50 us | max safe rate Hz | std rate |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | gelu | f32-portable | flash | 10000 | 261.8 | 62,831 | 297.9 | 312.3 | 74,953 | 983.4 | — | 1,601 | 1,000 Hz |
| 64 | gelu | f32-portable | ram | 10000 | 249.8 | 59,953 | 256.3 | 260.8 | 62,589 | 261.4 | — | 1,917 | 1,000 Hz |
| 64 | relu | f32-portable | flash | 10000 | 150.3 | 36,084 | 166.1 | 170.0 | 40,800 | 729.8 | — | 2,941 | 2,000 Hz |
| 64 | relu | f32-portable | ram | 10000 | 150.3 | 36,084 | 154.2 | 154.2 | 37,004 | 154.3 | — | 3,243 | 2,000 Hz |
| 64 | sigmoid | f32-portable | flash | 8000 | 360.4 | 86,500 | 383.9 | 396.7 | 95,203 | 1,003.7 | — | 1,260 | 1,000 Hz |
| 64 | sigmoid | f32-portable | ram | 9000 | 313.0 | 75,113 | 318.0 | 318.5 | 76,439 | 321.2 | — | 1,570 | 1,000 Hz |
| 64 | tanh | f32-portable | flash | 7000 | 374.4 | 89,852 | 389.9 | 397.1 | 95,313 | 1,086.6 | — | 1,259 | 1,000 Hz |
| 64 | tanh | f32-portable | ram | 8000 | 338.7 | 81,287 | 345.8 | 347.5 | 83,390 | 348.0 | — | 1,439 | 1,000 Hz |
| 64 | gelu | i8-portable | flash | 6000 | 438.4 | 105,210 | 442.2 | 442.4 | 106,181 | 477.6 | 425.7 | 1,130 | 1,000 Hz |
| 64 | gelu | i8-portable | ram | 6000 | 438.4 | 105,210 | 442.2 | 442.3 | 106,158 | 442.5 | 425.7 | 1,130 | 1,000 Hz |
| 64 | relu | i8-portable | flash | 6000 | 438.9 | 105,341 | 442.8 | 442.9 | 106,302 | 498.0 | 426.2 | 1,129 | 1,000 Hz |
| 64 | relu | i8-portable | ram | 6000 | 438.9 | 105,342 | 442.8 | 442.9 | 106,286 | 442.9 | 426.2 | 1,129 | 1,000 Hz |
| 64 | sigmoid | i8-portable | flash | 6000 | 438.4 | 105,213 | 442.2 | 442.5 | 106,196 | 513.0 | 425.7 | 1,130 | 1,000 Hz |
| 64 | sigmoid | i8-portable | ram | 6000 | 438.4 | 105,213 | 442.2 | 442.4 | 106,164 | 442.5 | 425.7 | 1,130 | 1,000 Hz |
| 64 | tanh | i8-portable | flash | 6000 | 438.4 | 105,210 | 442.2 | 445.7 | 106,960 | 462.1 | 425.7 | 1,122 | 1,000 Hz |
| 64 | tanh | i8-portable | ram | 6000 | 438.4 | 105,210 | 442.2 | 442.4 | 106,166 | 442.5 | 425.7 | 1,130 | 1,000 Hz |
| 128 | gelu | f32-portable | flash | 256 | 11,707.6 | 2,809,830 | 11,855.8 | ≈max | ≈max | 11,858.3 | — | 42 | <100 Hz |
| 128 | gelu | f32-portable | ram | 4000 | 672.5 | 161,409 | 678.9 | 682.0 | 163,684 | 682.1 | — | 733 | 500 Hz |
| 128 | relu | f32-portable | flash | 266 | 11,242.9 | 2,698,284 | 11,246.5 | ≈max | ≈max | 11,247.0 | — | 44 | <100 Hz |
| 128 | relu | f32-portable | ram | 6000 | 471.2 | 113,093 | 475.0 | 475.1 | 114,012 | 475.1 | — | 1,053 | 1,000 Hz |
| 128 | sigmoid | f32-portable | flash | 251 | 11,898.6 | 2,855,673 | 11,957.4 | ≈max | ≈max | 11,957.6 | — | 42 | <100 Hz |
| 128 | sigmoid | f32-portable | ram | 3000 | 800.7 | 192,166 | 804.6 | 805.2 | 193,256 | 805.7 | — | 621 | 500 Hz |
| 128 | tanh | f32-portable | flash | 249 | 12,013.8 | 2,883,309 | 12,116.9 | ≈max | ≈max | 12,122.6 | — | 41 | <100 Hz |
| 128 | tanh | f32-portable | ram | 3000 | 847.4 | 203,365 | 857.0 | 858.6 | 206,065 | 859.0 | — | 582 | 500 Hz |
| 128 | gelu | i8-portable | flash | 2000 | 1,330.8 | 319,387 | 1,378.1 | 1,382.0 | 331,680 | 2,079.8 | 1,298.1 | 362 | 200 Hz |
| 128 | gelu | i8-portable | ram | 2000 | 1,271.4 | 305,135 | 1,275.4 | 1,275.6 | 306,133 | 1,275.6 | 1,258.6 | 392 | 200 Hz |
| 128 | relu | i8-portable | flash | 2000 | 1,272.4 | 305,386 | 1,288.3 | 1,292.5 | 310,198 | 1,694.6 | 1,259.7 | 387 | 200 Hz |
| 128 | relu | i8-portable | ram | 2000 | 1,272.4 | 305,386 | 1,276.4 | 1,276.7 | 306,407 | 1,276.7 | 1,259.6 | 392 | 200 Hz |
| 128 | sigmoid | i8-portable | flash | 2000 | 1,271.4 | 305,131 | 1,287.1 | 1,291.1 | 309,869 | 1,690.0 | 1,258.6 | 387 | 200 Hz |
| 128 | sigmoid | i8-portable | ram | 2000 | 1,271.4 | 305,127 | 1,275.3 | 1,275.5 | 306,116 | 1,275.7 | 1,258.6 | 392 | 200 Hz |
| 128 | tanh | i8-portable | flash | 2000 | 1,330.8 | 319,383 | 1,378.2 | 1,382.2 | 331,730 | 2,098.6 | 1,298.0 | 362 | 200 Hz |
| 128 | tanh | i8-portable | ram | 2000 | 1,271.4 | 305,138 | 1,275.4 | 1,275.6 | 306,136 | 1,275.6 | 1,258.6 | 392 | 200 Hz |
| 256 | gelu | f32-portable | flash | 73 | 40,592.5 | 9,742,199 | 40,772.1 | ≈max | ≈max | 40,810.5 | — | 12 | <100 Hz |
| 256 | relu | f32-portable | flash | 76 | 39,267.4 | 9,424,180 | 39,271.5 | ≈max | ≈max | 39,271.5 | — | 13 | <100 Hz |
| 256 | sigmoid | f32-portable | flash | 72 | 41,220.1 | 9,892,828 | 41,260.7 | ≈max | ≈max | 41,263.3 | — | 12 | <100 Hz |
| 256 | tanh | f32-portable | flash | 72 | 41,644.0 | 9,994,550 | 41,705.9 | ≈max | ≈max | 41,711.6 | — | 12 | <100 Hz |
| 256 | gelu | i8-portable | flash | 208 | 14,386.7 | 3,452,813 | 14,411.1 | ≈max | ≈max | 14,414.2 | 14,353.3 | 35 | <100 Hz |
| 256 | gelu | i8-portable | ram | 719 | 4,169.8 | 1,000,749 | 4,173.9 | ≈max | ≈max | 4,174.4 | 4,157.0 | 120 | 100 Hz |
| 256 | relu | i8-portable | flash | 209 | 14,321.1 | 3,437,061 | 14,324.0 | ≈max | ≈max | 14,325.5 | 14,288.4 | 35 | <100 Hz |
| 256 | relu | i8-portable | ram | 719 | 4,172.0 | 1,001,278 | 4,176.1 | ≈max | ≈max | 4,176.4 | 4,159.2 | 120 | 100 Hz |
| 256 | sigmoid | i8-portable | flash | 208 | 14,400.2 | 3,456,050 | 14,423.4 | ≈max | ≈max | 14,426.9 | 14,367.3 | 35 | <100 Hz |
| 256 | sigmoid | i8-portable | ram | 719 | 4,169.9 | 1,000,767 | 4,174.0 | ≈max | ≈max | 4,174.3 | 4,157.1 | 120 | 100 Hz |
| 256 | tanh | i8-portable | flash | 208 | 14,387.0 | 3,452,880 | 14,412.6 | ≈max | ≈max | 14,419.2 | 14,353.7 | 35 | <100 Hz |
| 256 | tanh | i8-portable | ram | 719 | 4,169.9 | 1,000,780 | 4,174.1 | ≈max | ≈max | 4,174.8 | 4,157.0 | 120 | 100 Hz |

Extra detail (min and the remaining cycle counts):

| H | act | kernel | placement | min us | min cycles | p99 cycles | max cycles |
|---|---|---|---|---:|---:|---:|---:|
| 64 | gelu | f32-portable | flash | 260.8 | 62,602 | 71,496 | 236,019 |
| 64 | gelu | f32-portable | ram | 249.0 | 59,766 | 61,521 | 62,748 |
| 64 | relu | f32-portable | flash | 150.3 | 36,084 | 39,866 | 175,159 |
| 64 | relu | f32-portable | ram | 150.3 | 36,084 | 37,003 | 37,024 |
| 64 | sigmoid | f32-portable | flash | 350.1 | 84,026 | 92,142 | 240,884 |
| 64 | sigmoid | f32-portable | ram | 308.8 | 74,109 | 76,315 | 77,100 |
| 64 | tanh | f32-portable | flash | 362.8 | 87,062 | 93,585 | 260,793 |
| 64 | tanh | f32-portable | ram | 327.3 | 78,550 | 83,001 | 83,518 |
| 64 | gelu | i8-portable | flash | 437.6 | 105,034 | 106,123 | 114,634 |
| 64 | gelu | i8-portable | ram | 437.6 | 105,034 | 106,122 | 106,190 |
| 64 | relu | i8-portable | flash | 438.2 | 105,175 | 106,263 | 119,524 |
| 64 | relu | i8-portable | ram | 438.2 | 105,175 | 106,260 | 106,308 |
| 64 | sigmoid | i8-portable | flash | 437.7 | 105,049 | 106,132 | 123,111 |
| 64 | sigmoid | i8-portable | ram | 437.7 | 105,049 | 106,127 | 106,203 |
| 64 | tanh | i8-portable | flash | 437.7 | 105,039 | 106,133 | 110,906 |
| 64 | tanh | i8-portable | ram | 437.7 | 105,039 | 106,130 | 106,201 |
| 128 | gelu | f32-portable | flash | 11,659.3 | 2,798,229 | 2,845,398 | 2,846,001 |
| 128 | gelu | f32-portable | ram | 668.0 | 160,324 | 162,931 | 163,702 |
| 128 | relu | f32-portable | flash | 11,242.6 | 2,698,230 | 2,699,166 | 2,699,291 |
| 128 | relu | f32-portable | ram | 470.6 | 112,948 | 113,992 | 114,031 |
| 128 | sigmoid | f32-portable | flash | 11,865.6 | 2,847,756 | 2,869,782 | 2,869,833 |
| 128 | sigmoid | f32-portable | ram | 791.3 | 189,908 | 193,112 | 193,359 |
| 128 | tanh | f32-portable | flash | 11,950.6 | 2,868,135 | 2,908,059 | 2,909,415 |
| 128 | tanh | f32-portable | ram | 829.1 | 198,991 | 205,670 | 206,155 |
| 128 | gelu | i8-portable | flash | 1,329.9 | 319,187 | 330,741 | 499,163 |
| 128 | gelu | i8-portable | ram | 1,270.6 | 304,944 | 306,089 | 306,143 |
| 128 | relu | i8-portable | flash | 1,271.5 | 305,169 | 309,181 | 406,693 |
| 128 | relu | i8-portable | ram | 1,271.5 | 305,169 | 306,343 | 306,416 |
| 128 | sigmoid | i8-portable | flash | 1,270.6 | 304,953 | 308,907 | 405,610 |
| 128 | sigmoid | i8-portable | ram | 1,270.6 | 304,945 | 306,074 | 306,167 |
| 128 | tanh | i8-portable | flash | 1,329.9 | 319,180 | 330,759 | 503,669 |
| 128 | tanh | i8-portable | ram | 1,270.6 | 304,937 | 306,092 | 306,151 |
| 256 | gelu | f32-portable | flash | 40,534.8 | 9,728,354 | 9,785,293 | 9,794,531 |
| 256 | relu | f32-portable | flash | 39,267.0 | 9,424,072 | 9,425,165 | 9,425,167 |
| 256 | sigmoid | f32-portable | flash | 41,189.0 | 9,885,368 | 9,902,573 | 9,903,194 |
| 256 | tanh | f32-portable | flash | 41,580.7 | 9,979,359 | 10,009,406 | 10,010,795 |
| 256 | gelu | i8-portable | flash | 14,350.5 | 3,444,127 | 3,458,668 | 3,459,418 |
| 256 | gelu | i8-portable | ram | 4,168.8 | 1,000,505 | 1,001,743 | 1,001,851 |
| 256 | relu | i8-portable | flash | 14,312.0 | 3,434,874 | 3,437,769 | 3,438,125 |
| 256 | relu | i8-portable | ram | 4,171.1 | 1,001,060 | 1,002,271 | 1,002,346 |
| 256 | sigmoid | i8-portable | flash | 14,378.6 | 3,450,864 | 3,461,620 | 3,462,452 |
| 256 | sigmoid | i8-portable | ram | 4,168.6 | 1,000,476 | 1,001,758 | 1,001,843 |
| 256 | tanh | i8-portable | flash | 14,360.9 | 3,446,621 | 3,459,013 | 3,460,605 |
| 256 | tanh | i8-portable | ram | 4,169.1 | 1,000,589 | 1,001,776 | 1,001,945 |

![Time per pass vs network width, by kernel and placement](plots/latency_vs_h.png)

Max safe loop rate = 0.5 / isolation p99.9 (a pass uses at most 50% of the loop period). Under a same-core interrupt divide by its slowdown in the next section. Configs with n < 1000 use the max instead of p99.9.

![Max safe loop rate per setup](plots/safe_rate.png)

## Disturbance inflation

p99.9 (and p50) under a periodic interrupt divided by the same config in isolation. `FLAG` = the ISR fired more than 5% away from rate x timed duration, so the disturbance was not what its label says.

| H | act | kernel | placement | rate Hz | body us | core | n | p50 us | p99.9 us | iso p99.9 us | p99.9 inflation | p50 inflation | fires/expected |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | gelu | f32-portable | flash | 10000 | 5 | other | 10000 | 266.5 | 316.5 | 312.3 | 1.01x | 1.02x | 1.000 |
| 64 | gelu | f32-portable | flash | 10000 | 5 | same | 10000 | 288.0 | 348.3 | 312.3 | 1.12x | 1.10x | 1.000 |
| 64 | gelu | f32-portable | flash | 50000 | 1 | same | 10000 | 342.4 | 411.5 | 312.3 | 1.32x | 1.31x | 1.000 |
| 64 | gelu | f32-portable | ram | 10000 | 5 | other | 10000 | 254.7 | 264.4 | 260.8 | 1.01x | 1.02x | 1.000 |
| 64 | gelu | f32-portable | ram | 10000 | 5 | same | 10000 | 275.9 | 286.9 | 260.8 | 1.10x | 1.10x | 1.000 |
| 64 | gelu | f32-portable | ram | 50000 | 1 | same | 10000 | 329.6 | 341.4 | 260.8 | 1.31x | 1.32x | 1.000 |
| 64 | relu | f32-portable | flash | 10000 | 5 | other | 10000 | 152.9 | 172.6 | 170.0 | 1.02x | 1.02x | 1.001 |
| 64 | relu | f32-portable | flash | 10000 | 5 | same | 10000 | 167.8 | 187.4 | 170.0 | 1.10x | 1.12x | 1.001 |
| 64 | relu | f32-portable | flash | 50000 | 1 | same | 10000 | 197.5 | 221.9 | 170.0 | 1.31x | 1.31x | 1.001 |
| 64 | relu | f32-portable | ram | 10000 | 5 | other | 10000 | 152.9 | 156.8 | 154.2 | 1.02x | 1.02x | 1.000 |
| 64 | relu | f32-portable | ram | 10000 | 5 | same | 10000 | 167.8 | 171.6 | 154.2 | 1.11x | 1.12x | 1.000 |
| 64 | relu | f32-portable | ram | 50000 | 1 | same | 10000 | 197.5 | 206.0 | 154.2 | 1.34x | 1.31x | 1.000 |
| 64 | sigmoid | f32-portable | flash | 10000 | 5 | other | 8000 | 365.1 | 398.6 | 396.7 | 1.00x | 1.01x | 1.001 |
| 64 | sigmoid | f32-portable | flash | 10000 | 5 | same | 8000 | 395.4 | 437.1 | 396.7 | 1.10x | 1.10x | 1.000 |
| 64 | sigmoid | f32-portable | flash | 50000 | 1 | same | 8000 | 468.2 | 514.8 | 396.7 | 1.30x | 1.30x | 1.000 |
| 64 | sigmoid | f32-portable | ram | 10000 | 5 | other | 9000 | 317.4 | 323.5 | 318.5 | 1.02x | 1.01x | 1.000 |
| 64 | sigmoid | f32-portable | ram | 10000 | 5 | same | 9000 | 343.3 | 354.1 | 318.5 | 1.11x | 1.10x | 1.000 |
| 64 | sigmoid | f32-portable | ram | 50000 | 1 | same | 9000 | 415.2 | 425.1 | 318.5 | 1.33x | 1.33x | 1.000 |
| 64 | tanh | f32-portable | flash | 10000 | 5 | other | 7000 | 378.6 | 402.6 | 397.1 | 1.01x | 1.01x | 1.000 |
| 64 | tanh | f32-portable | flash | 10000 | 5 | same | 7000 | 409.8 | 439.6 | 397.1 | 1.11x | 1.09x | 1.000 |
| 64 | tanh | f32-portable | flash | 50000 | 1 | same | 7000 | 489.2 | 520.4 | 397.1 | 1.31x | 1.31x | 1.000 |
| 64 | tanh | f32-portable | ram | 10000 | 5 | other | 8000 | 343.0 | 352.4 | 347.5 | 1.01x | 1.01x | 1.000 |
| 64 | tanh | f32-portable | ram | 10000 | 5 | same | 8000 | 372.5 | 381.2 | 347.5 | 1.10x | 1.10x | 1.000 |
| 64 | tanh | f32-portable | ram | 50000 | 1 | same | 8000 | 447.4 | 458.6 | 347.5 | 1.32x | 1.32x | 1.000 |
| 64 | gelu | i8-portable | flash | 10000 | 5 | other | 6000 | 440.5 | 444.7 | 442.4 | 1.01x | 1.00x | 1.000 |
| 64 | gelu | i8-portable | flash | 10000 | 5 | same | 6000 | 481.9 | 486.0 | 442.4 | 1.10x | 1.10x | 1.000 |
| 64 | gelu | i8-portable | flash | 50000 | 1 | same | 6000 | 576.7 | 579.7 | 442.4 | 1.31x | 1.32x | 1.000 |
| 64 | gelu | i8-portable | ram | 10000 | 5 | other | 6000 | 440.5 | 445.3 | 442.3 | 1.01x | 1.00x | 1.000 |
| 64 | gelu | i8-portable | ram | 10000 | 5 | same | 6000 | 481.9 | 484.3 | 442.3 | 1.09x | 1.10x | 1.000 |
| 64 | gelu | i8-portable | ram | 50000 | 1 | same | 6000 | 575.3 | 577.7 | 442.3 | 1.31x | 1.31x | 1.000 |
| 64 | relu | i8-portable | flash | 10000 | 5 | other | 6000 | 441.1 | 445.3 | 442.9 | 1.01x | 1.01x | 1.000 |
| 64 | relu | i8-portable | flash | 10000 | 5 | same | 6000 | 482.4 | 486.7 | 442.9 | 1.10x | 1.10x | 1.000 |
| 64 | relu | i8-portable | flash | 50000 | 1 | same | 6000 | 578.9 | 580.1 | 442.9 | 1.31x | 1.32x | 1.000 |
| 64 | relu | i8-portable | ram | 10000 | 5 | other | 6000 | 441.1 | 445.6 | 442.9 | 1.01x | 1.00x | 1.000 |
| 64 | relu | i8-portable | ram | 10000 | 5 | same | 6000 | 482.4 | 486.5 | 442.9 | 1.10x | 1.10x | 1.000 |
| 64 | relu | i8-portable | ram | 50000 | 1 | same | 6000 | 578.9 | 580.5 | 442.9 | 1.31x | 1.32x | 1.000 |
| 64 | sigmoid | i8-portable | flash | 10000 | 5 | other | 6000 | 440.5 | 444.8 | 442.5 | 1.01x | 1.00x | 1.000 |
| 64 | sigmoid | i8-portable | flash | 10000 | 5 | same | 6000 | 481.9 | 484.5 | 442.5 | 1.09x | 1.10x | 1.000 |
| 64 | sigmoid | i8-portable | flash | 50000 | 1 | same | 6000 | 575.1 | 577.6 | 442.5 | 1.31x | 1.31x | 1.000 |
| 64 | sigmoid | i8-portable | ram | 10000 | 5 | other | 6000 | 440.5 | 444.6 | 442.4 | 1.01x | 1.00x | 1.000 |
| 64 | sigmoid | i8-portable | ram | 10000 | 5 | same | 6000 | 481.9 | 486.0 | 442.4 | 1.10x | 1.10x | 1.000 |
| 64 | sigmoid | i8-portable | ram | 50000 | 1 | same | 6000 | 575.6 | 578.0 | 442.4 | 1.31x | 1.31x | 1.000 |
| 64 | tanh | i8-portable | flash | 10000 | 5 | other | 6000 | 440.6 | 444.9 | 445.7 | 1.00x | 1.00x | 1.000 |
| 64 | tanh | i8-portable | flash | 10000 | 5 | same | 6000 | 482.0 | 489.5 | 445.7 | 1.10x | 1.10x | 1.000 |
| 64 | tanh | i8-portable | flash | 50000 | 1 | same | 6000 | 576.0 | 581.3 | 445.7 | 1.30x | 1.31x | 1.000 |
| 64 | tanh | i8-portable | ram | 10000 | 5 | other | 6000 | 440.5 | 444.6 | 442.4 | 1.01x | 1.00x | 1.000 |
| 64 | tanh | i8-portable | ram | 10000 | 5 | same | 6000 | 481.9 | 484.4 | 442.4 | 1.09x | 1.10x | 1.000 |
| 64 | tanh | i8-portable | ram | 50000 | 1 | same | 6000 | 578.3 | 579.5 | 442.4 | 1.31x | 1.32x | 1.000 |
| 128 | gelu | f32-portable | flash | 10000 | 5 | other | 256 | 11,729.8 | ≈max | 11,857.7 | 1.00x | 1.00x | 1.000 |
| 128 | gelu | f32-portable | flash | 10000 | 5 | same | 256 | 12,691.6 | ≈max | 11,857.7 | 1.08x | 1.08x | 1.000 |
| 128 | gelu | f32-portable | flash | 50000 | 1 | same | 256 | 13,984.1 | ≈max | 11,857.7 | 1.20x | 1.19x | 1.000 |
| 128 | gelu | f32-portable | ram | 10000 | 5 | other | 4000 | 683.3 | 693.0 | 682.0 | 1.02x | 1.02x | 1.000 |
| 128 | gelu | f32-portable | ram | 10000 | 5 | same | 4000 | 735.9 | 751.5 | 682.0 | 1.10x | 1.09x | 1.000 |
| 128 | gelu | f32-portable | ram | 50000 | 1 | same | 4000 | 879.9 | 894.2 | 682.0 | 1.31x | 1.31x | 1.000 |
| 128 | relu | f32-portable | flash | 10000 | 5 | other | 266 | 11,243.1 | ≈max | 11,246.9 | 1.00x | 1.00x | 1.000 |
| 128 | relu | f32-portable | flash | 10000 | 5 | same | 266 | 11,929.0 | ≈max | 11,246.9 | 1.06x | 1.06x | 1.000 |
| 128 | relu | f32-portable | flash | 50000 | 1 | same | 266 | 13,604.0 | ≈max | 11,246.9 | 1.21x | 1.21x | 1.000 |
| 128 | relu | f32-portable | ram | 10000 | 5 | other | 6000 | 481.4 | 485.2 | 475.1 | 1.02x | 1.02x | 1.000 |
| 128 | relu | f32-portable | ram | 10000 | 5 | same | 6000 | 517.9 | 527.6 | 475.1 | 1.11x | 1.10x | 1.000 |
| 128 | relu | f32-portable | ram | 50000 | 1 | same | 6000 | 620.5 | 626.4 | 475.1 | 1.32x | 1.32x | 1.000 |
| 128 | sigmoid | f32-portable | flash | 10000 | 5 | other | 251 | 11,912.1 | ≈max | 11,957.6 | 1.00x | 1.00x | 1.000 |
| 128 | sigmoid | f32-portable | flash | 10000 | 5 | same | 251 | 12,895.2 | ≈max | 11,957.6 | 1.08x | 1.08x | 1.000 |
| 128 | sigmoid | f32-portable | flash | 50000 | 1 | same | 251 | 14,047.6 | ≈max | 11,957.6 | 1.18x | 1.18x | 1.000 |
| 128 | sigmoid | f32-portable | ram | 10000 | 5 | other | 3000 | 811.8 | 817.7 | 805.2 | 1.02x | 1.01x | 1.000 |
| 128 | sigmoid | f32-portable | ram | 10000 | 5 | same | 3000 | 880.2 | 886.1 | 805.2 | 1.10x | 1.10x | 1.000 |
| 128 | sigmoid | f32-portable | ram | 50000 | 1 | same | 3000 | 1,057.9 | 1,069.4 | 805.2 | 1.33x | 1.32x | 1.000 |
| 128 | tanh | f32-portable | flash | 10000 | 5 | other | 249 | 12,028.7 | ≈max | 12,122.3 | 1.00x | 1.00x | 1.000 |
| 128 | tanh | f32-portable | flash | 10000 | 5 | same | 249 | 12,971.1 | ≈max | 12,122.3 | 1.08x | 1.08x | 1.000 |
| 128 | tanh | f32-portable | flash | 50000 | 1 | same | 249 | 14,144.0 | ≈max | 12,122.3 | 1.18x | 1.18x | 1.000 |
| 128 | tanh | f32-portable | ram | 10000 | 5 | other | 3000 | 858.6 | 870.4 | 858.6 | 1.01x | 1.01x | 1.000 |
| 128 | tanh | f32-portable | ram | 10000 | 5 | same | 3000 | 929.1 | 946.8 | 858.6 | 1.10x | 1.10x | 1.000 |
| 128 | tanh | f32-portable | ram | 50000 | 1 | same | 3000 | 1,120.1 | 1,139.0 | 858.6 | 1.33x | 1.32x | 1.000 |
| 128 | gelu | i8-portable | flash | 10000 | 5 | other | 2000 | 1,335.1 | 1,386.7 | 1,382.0 | 1.00x | 1.00x | 1.000 |
| 128 | gelu | i8-portable | flash | 10000 | 5 | same | 2000 | 1,458.1 | 1,514.4 | 1,382.0 | 1.10x | 1.10x | 1.000 |
| 128 | gelu | i8-portable | flash | 50000 | 1 | same | 2000 | 1,732.2 | 1,794.9 | 1,382.0 | 1.30x | 1.30x | 1.000 |
| 128 | gelu | i8-portable | ram | 10000 | 5 | other | 2000 | 1,275.4 | 1,279.8 | 1,275.6 | 1.00x | 1.00x | 1.000 |
| 128 | gelu | i8-portable | ram | 10000 | 5 | same | 2000 | 1,393.5 | 1,397.6 | 1,275.6 | 1.10x | 1.10x | 1.000 |
| 128 | gelu | i8-portable | ram | 50000 | 1 | same | 2000 | 1,667.5 | 1,672.9 | 1,275.6 | 1.31x | 1.31x | 1.000 |
| 128 | relu | i8-portable | flash | 10000 | 5 | other | 2000 | 1,276.6 | 1,296.4 | 1,292.5 | 1.00x | 1.00x | 1.000 |
| 128 | relu | i8-portable | flash | 10000 | 5 | same | 2000 | 1,394.5 | 1,419.2 | 1,292.5 | 1.10x | 1.10x | 1.000 |
| 128 | relu | i8-portable | flash | 50000 | 1 | same | 2000 | 1,664.4 | 1,693.2 | 1,292.5 | 1.31x | 1.31x | 1.000 |
| 128 | relu | i8-portable | ram | 10000 | 5 | other | 2000 | 1,276.5 | 1,281.2 | 1,276.7 | 1.00x | 1.00x | 1.000 |
| 128 | relu | i8-portable | ram | 10000 | 5 | same | 2000 | 1,394.5 | 1,398.7 | 1,276.7 | 1.10x | 1.10x | 1.000 |
| 128 | relu | i8-portable | ram | 50000 | 1 | same | 2000 | 1,668.8 | 1,673.9 | 1,276.7 | 1.31x | 1.31x | 1.000 |
| 128 | sigmoid | i8-portable | flash | 10000 | 5 | other | 2000 | 1,275.4 | 1,295.1 | 1,291.1 | 1.00x | 1.00x | 1.000 |
| 128 | sigmoid | i8-portable | flash | 10000 | 5 | same | 2000 | 1,393.7 | 1,421.9 | 1,291.1 | 1.10x | 1.10x | 1.000 |
| 128 | sigmoid | i8-portable | flash | 50000 | 1 | same | 2000 | 1,667.2 | 1,693.0 | 1,291.1 | 1.31x | 1.31x | 1.000 |
| 128 | sigmoid | i8-portable | ram | 10000 | 5 | other | 2000 | 1,275.3 | 1,279.5 | 1,275.5 | 1.00x | 1.00x | 1.000 |
| 128 | sigmoid | i8-portable | ram | 10000 | 5 | same | 2000 | 1,394.6 | 1,398.7 | 1,275.5 | 1.10x | 1.10x | 1.000 |
| 128 | sigmoid | i8-portable | ram | 50000 | 1 | same | 2000 | 1,667.3 | 1,672.9 | 1,275.5 | 1.31x | 1.31x | 1.000 |
| 128 | tanh | i8-portable | flash | 10000 | 5 | other | 2000 | 1,334.6 | 1,386.1 | 1,382.2 | 1.00x | 1.00x | 1.000 |
| 128 | tanh | i8-portable | flash | 10000 | 5 | same | 2000 | 1,457.2 | 1,521.1 | 1,382.2 | 1.10x | 1.10x | 1.000 |
| 128 | tanh | i8-portable | flash | 50000 | 1 | same | 2000 | 1,734.6 | 1,797.8 | 1,382.2 | 1.30x | 1.30x | 1.000 |
| 128 | tanh | i8-portable | ram | 10000 | 5 | other | 2000 | 1,275.4 | 1,279.7 | 1,275.6 | 1.00x | 1.00x | 1.000 |
| 128 | tanh | i8-portable | ram | 10000 | 5 | same | 2000 | 1,393.5 | 1,397.5 | 1,275.6 | 1.10x | 1.10x | 1.000 |
| 128 | tanh | i8-portable | ram | 50000 | 1 | same | 2000 | 1,667.0 | 1,672.9 | 1,275.6 | 1.31x | 1.31x | 1.000 |
| 256 | gelu | f32-portable | flash | 10000 | 5 | other | 73 | 40,633.6 | ≈max | 40,806.7 | 1.00x | 1.00x | 1.000 |
| 256 | gelu | f32-portable | flash | 10000 | 5 | same | 73 | 43,675.2 | ≈max | 40,806.7 | 1.08x | 1.08x | 1.000 |
| 256 | gelu | f32-portable | flash | 50000 | 1 | same | 73 | 48,799.9 | ≈max | 40,806.7 | 1.20x | 1.20x | 1.000 |
| 256 | relu | f32-portable | flash | 10000 | 5 | other | 76 | 39,408.2 | ≈max | 39,271.5 | 1.00x | 1.00x | 1.000 |
| 256 | relu | f32-portable | flash | 10000 | 5 | same | 76 | 41,645.1 | ≈max | 39,271.5 | 1.06x | 1.06x | 1.000 |
| 256 | relu | f32-portable | flash | 50000 | 1 | same | 76 | 47,684.0 | ≈max | 39,271.5 | 1.21x | 1.21x | 1.000 |
| 256 | sigmoid | f32-portable | flash | 10000 | 5 | other | 72 | 41,276.1 | ≈max | 41,263.0 | 1.00x | 1.00x | 1.000 |
| 256 | sigmoid | f32-portable | flash | 10000 | 5 | same | 72 | 44,433.5 | ≈max | 41,263.0 | 1.08x | 1.08x | 1.000 |
| 256 | sigmoid | f32-portable | flash | 50000 | 1 | same | 72 | 49,264.0 | ≈max | 41,263.0 | 1.20x | 1.20x | 1.000 |
| 256 | tanh | f32-portable | flash | 10000 | 5 | other | 72 | 41,693.6 | ≈max | 41,711.1 | 1.00x | 1.00x | 1.000 |
| 256 | tanh | f32-portable | flash | 10000 | 5 | same | 72 | 44,899.9 | ≈max | 41,711.1 | 1.08x | 1.08x | 1.000 |
| 256 | tanh | f32-portable | flash | 50000 | 1 | same | 72 | 49,675.8 | ≈max | 41,711.1 | 1.19x | 1.19x | 1.000 |
| 256 | gelu | i8-portable | flash | 10000 | 5 | other | 208 | 14,393.9 | ≈max | 14,413.6 | 1.00x | 1.00x | 1.000 |
| 256 | gelu | i8-portable | flash | 10000 | 5 | same | 208 | 15,494.3 | ≈max | 14,413.6 | 1.08x | 1.08x | 1.000 |
| 256 | gelu | i8-portable | flash | 50000 | 1 | same | 208 | 17,145.4 | ≈max | 14,413.6 | 1.19x | 1.19x | 1.000 |
| 256 | gelu | i8-portable | ram | 10000 | 5 | other | 719 | 4,177.1 | ≈max | 4,174.3 | 1.00x | 1.00x | 1.000 |
| 256 | gelu | i8-portable | ram | 10000 | 5 | same | 719 | 4,571.7 | ≈max | 4,174.3 | 1.10x | 1.10x | 1.000 |
| 256 | gelu | i8-portable | ram | 50000 | 1 | same | 719 | 5,466.4 | ≈max | 4,174.3 | 1.31x | 1.31x | 1.000 |
| 256 | relu | i8-portable | flash | 10000 | 5 | other | 209 | 14,322.5 | ≈max | 14,325.3 | 1.00x | 1.00x | 1.000 |
| 256 | relu | i8-portable | flash | 10000 | 5 | same | 209 | 15,399.9 | ≈max | 14,325.3 | 1.08x | 1.08x | 1.000 |
| 256 | relu | i8-portable | flash | 50000 | 1 | same | 209 | 17,139.9 | ≈max | 14,325.3 | 1.20x | 1.20x | 1.000 |
| 256 | relu | i8-portable | ram | 10000 | 5 | other | 719 | 4,179.5 | ≈max | 4,176.4 | 1.00x | 1.00x | 1.000 |
| 256 | relu | i8-portable | ram | 10000 | 5 | same | 719 | 4,572.8 | ≈max | 4,176.4 | 1.10x | 1.10x | 1.000 |
| 256 | relu | i8-portable | ram | 50000 | 1 | same | 719 | 5,466.8 | ≈max | 4,176.4 | 1.31x | 1.31x | 1.000 |
| 256 | sigmoid | i8-portable | flash | 10000 | 5 | other | 208 | 14,408.6 | ≈max | 14,426.4 | 1.00x | 1.00x | 1.000 |
| 256 | sigmoid | i8-portable | flash | 10000 | 5 | same | 208 | 15,541.3 | ≈max | 14,426.4 | 1.08x | 1.08x | 1.000 |
| 256 | sigmoid | i8-portable | flash | 50000 | 1 | same | 208 | 17,248.8 | ≈max | 14,426.4 | 1.20x | 1.20x | 1.000 |
| 256 | sigmoid | i8-portable | ram | 10000 | 5 | other | 719 | 4,177.1 | ≈max | 4,174.2 | 1.00x | 1.00x | 1.000 |
| 256 | sigmoid | i8-portable | ram | 10000 | 5 | same | 719 | 4,564.2 | ≈max | 4,174.2 | 1.09x | 1.09x | 1.000 |
| 256 | sigmoid | i8-portable | ram | 50000 | 1 | same | 719 | 5,467.1 | ≈max | 4,174.2 | 1.31x | 1.31x | 1.000 |
| 256 | tanh | i8-portable | flash | 10000 | 5 | other | 208 | 14,394.6 | ≈max | 14,418.5 | 1.00x | 1.00x | 1.000 |
| 256 | tanh | i8-portable | flash | 10000 | 5 | same | 208 | 15,499.1 | ≈max | 14,418.5 | 1.08x | 1.08x | 1.000 |
| 256 | tanh | i8-portable | flash | 50000 | 1 | same | 208 | 17,234.3 | ≈max | 14,418.5 | 1.20x | 1.20x | 1.000 |
| 256 | tanh | i8-portable | ram | 10000 | 5 | other | 719 | 4,177.3 | ≈max | 4,174.5 | 1.00x | 1.00x | 1.000 |
| 256 | tanh | i8-portable | ram | 10000 | 5 | same | 719 | 4,570.7 | ≈max | 4,174.5 | 1.10x | 1.10x | 1.000 |
| 256 | tanh | i8-portable | ram | 50000 | 1 | same | 719 | 5,451.9 | ≈max | 4,174.5 | 1.31x | 1.31x | 1.000 |

![Slowdown from periodic interrupts](plots/inflation.png)

## int8 vs float (isolation, e2e p50)

Speedup = f32-portable e2e p50 / int8 e2e p50, same H, activation and placement. e2e includes input quantize and output dequantize. Error is int8 device output vs the float reference on the CHECK inputs (max abs; relative RMS).

| H | act | kernel | placement | f32 p50 us | int8 p50 us | speedup | int8 kern p50 us | max abs err | rel rms err |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 64 | gelu | i8-portable | flash | 261.8 | 438.4 | 0.60x | 425.7 | 0.0045 | 0.0196 |
| 64 | gelu | i8-portable | ram | 249.8 | 438.4 | 0.57x | 425.7 | 0.0045 | 0.0196 |
| 64 | relu | i8-portable | flash | 150.3 | 438.9 | 0.34x | 426.2 | 0.0044 | 0.0131 |
| 64 | relu | i8-portable | ram | 150.3 | 438.9 | 0.34x | 426.2 | 0.0044 | 0.0131 |
| 64 | sigmoid | i8-portable | flash | 360.4 | 438.4 | 0.82x | 425.7 | 0.0040 | 0.0052 |
| 64 | sigmoid | i8-portable | ram | 313.0 | 438.4 | 0.71x | 425.7 | 0.0040 | 0.0052 |
| 64 | tanh | i8-portable | flash | 374.4 | 438.4 | 0.85x | 425.7 | 0.0108 | 0.0180 |
| 64 | tanh | i8-portable | ram | 338.7 | 438.4 | 0.77x | 425.7 | 0.0108 | 0.0180 |
| 128 | gelu | i8-portable | flash | 11,707.6 | 1,330.8 | 8.80x | 1,298.1 | 0.0051 | 0.0172 |
| 128 | gelu | i8-portable | ram | 672.5 | 1,271.4 | 0.53x | 1,258.6 | 0.0051 | 0.0172 |
| 128 | relu | i8-portable | flash | 11,242.9 | 1,272.4 | 8.84x | 1,259.7 | 0.0040 | 0.0142 |
| 128 | relu | i8-portable | ram | 471.2 | 1,272.4 | 0.37x | 1,259.6 | 0.0040 | 0.0142 |
| 128 | sigmoid | i8-portable | flash | 11,898.6 | 1,271.4 | 9.36x | 1,258.6 | 0.0056 | 0.0106 |
| 128 | sigmoid | i8-portable | ram | 800.7 | 1,271.4 | 0.63x | 1,258.6 | 0.0056 | 0.0106 |
| 128 | tanh | i8-portable | flash | 12,013.8 | 1,330.8 | 9.03x | 1,298.0 | 0.0102 | 0.0191 |
| 128 | tanh | i8-portable | ram | 847.4 | 1,271.4 | 0.67x | 1,258.6 | 0.0102 | 0.0191 |
| 256 | gelu | i8-portable | flash | 40,592.5 | 14,386.7 | 2.82x | 14,353.3 | 0.0040 | 0.0183 |
| 256 | relu | i8-portable | flash | 39,267.4 | 14,321.1 | 2.74x | 14,288.4 | 0.0035 | 0.0124 |
| 256 | sigmoid | i8-portable | flash | 41,220.1 | 14,400.2 | 2.86x | 14,367.3 | 0.0036 | 0.0037 |
| 256 | tanh | i8-portable | flash | 41,644.0 | 14,387.0 | 2.89x | 14,353.7 | 0.0100 | 0.0228 |

The plot compares each int8 setup with the fastest float32 setup that fits for the same network, which can be a different placement than the table's.

![int8 vs the fastest float32 setup](plots/int8_vs_float.png)

## What does not fit

Configs whose weights/buffers exceed the placement's capacity (NOFIT); no measurements exist for them.

| H | act | kernel | placement | rate Hz | body us | core | bytes needed | capacity |
|---|---|---|---|---:|---:|---:|---:|---:|
| 256 | relu | f32-portable | ram | 0 | 0 | same | 305,184 | 110,512 |
| 256 | gelu | f32-portable | ram | 0 | 0 | same | 305,184 | 110,512 |
| 256 | sigmoid | f32-portable | ram | 0 | 0 | same | 305,184 | 110,512 |
| 256 | tanh | f32-portable | ram | 0 | 0 | same | 305,184 | 110,512 |
| 256 | relu | f32-portable | ram | 10000 | 5 | same | 305,184 | 110,512 |
| 256 | relu | f32-portable | ram | 50000 | 1 | same | 305,184 | 110,512 |
| 256 | relu | f32-portable | ram | 10000 | 5 | other | 305,184 | 110,512 |
| 256 | gelu | f32-portable | ram | 10000 | 5 | same | 305,184 | 110,512 |
| 256 | gelu | f32-portable | ram | 50000 | 1 | same | 305,184 | 110,512 |
| 256 | gelu | f32-portable | ram | 10000 | 5 | other | 305,184 | 110,512 |
| 256 | sigmoid | f32-portable | ram | 10000 | 5 | same | 305,184 | 110,512 |
| 256 | sigmoid | f32-portable | ram | 50000 | 1 | same | 305,184 | 110,512 |
| 256 | sigmoid | f32-portable | ram | 10000 | 5 | other | 305,184 | 110,512 |
| 256 | tanh | f32-portable | ram | 10000 | 5 | same | 305,184 | 110,512 |
| 256 | tanh | f32-portable | ram | 50000 | 1 | same | 305,184 | 110,512 |
| 256 | tanh | f32-portable | ram | 10000 | 5 | other | 305,184 | 110,512 |

