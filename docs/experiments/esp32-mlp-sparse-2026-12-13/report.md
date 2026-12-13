# MLP forward-pass benchmark: esp32, run 20261213T051203Z

|  |  |
|---|---|
| board | esp32 |
| chip | ESP32-D0WD-V3-v3.1 |
| cpu | 240 MHz (240,000,000 Hz) |
| compiler | gcc-14.2.0 |
| flags | `-O2,__cplusplus=202002,fast_code=iram,libm=flash,divsf3=flash` |
| fixture hash | `0ae44000` |
| run id | 20261213T051203Z |
| profile | sparse |
| only isolation | False |
| sweep status | complete |
| git commit | ae585aaa6847 |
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
| 64 | gelu | f32-portable | flash | 10000 | 261.8 | 62,831 | 298.3 | 312.3 | 74,953 | 983.1 | — | 1,601 | 1,000 Hz |
| 64 | gelu | f32-portable | ram | 10000 | 249.8 | 59,953 | 256.4 | 260.8 | 62,589 | 261.6 | — | 1,917 | 1,000 Hz |
| 64 | relu | f32-portable | flash | 10000 | 150.3 | 36,084 | 166.1 | 170.0 | 40,799 | 729.6 | — | 2,941 | 2,000 Hz |
| 64 | relu | f32-portable | ram | 10000 | 150.3 | 36,084 | 154.2 | 154.2 | 37,004 | 154.3 | — | 3,243 | 2,000 Hz |
| 64 | sigmoid | f32-portable | flash | 10000 | 360.4 | 86,504 | 384.0 | 396.3 | 95,117 | 1,003.3 | — | 1,262 | 1,000 Hz |
| 64 | sigmoid | f32-portable | ram | 10000 | 313.0 | 75,113 | 318.0 | 318.5 | 76,449 | 321.1 | — | 1,570 | 1,000 Hz |
| 64 | tanh | f32-portable | flash | 10000 | 374.4 | 89,849 | 390.1 | 398.5 | 95,643 | 1,087.5 | — | 1,255 | 1,000 Hz |
| 64 | tanh | f32-portable | ram | 10000 | 338.7 | 81,287 | 345.9 | 347.5 | 83,390 | 348.0 | — | 1,439 | 1,000 Hz |
| 64 | gelu | i8-portable | flash | 10000 | 438.4 | 105,210 | 442.2 | 442.4 | 106,173 | 477.6 | 425.7 | 1,130 | 1,000 Hz |
| 64 | gelu | i8-portable | ram | 10000 | 438.4 | 105,210 | 442.2 | 442.3 | 106,147 | 442.5 | 425.7 | 1,131 | 1,000 Hz |
| 64 | relu | i8-portable | flash | 10000 | 438.9 | 105,342 | 442.8 | 443.1 | 106,336 | 498.0 | 426.3 | 1,128 | 1,000 Hz |
| 64 | relu | i8-portable | ram | 10000 | 438.9 | 105,341 | 442.8 | 442.9 | 106,294 | 443.0 | 426.2 | 1,129 | 1,000 Hz |
| 64 | sigmoid | i8-portable | flash | 10000 | 438.4 | 105,212 | 442.2 | 442.5 | 106,196 | 513.2 | 425.7 | 1,130 | 1,000 Hz |
| 64 | sigmoid | i8-portable | ram | 10000 | 438.4 | 105,211 | 442.2 | 442.4 | 106,165 | 442.5 | 425.7 | 1,130 | 1,000 Hz |
| 64 | tanh | i8-portable | flash | 10000 | 438.4 | 105,210 | 442.2 | 445.7 | 106,958 | 461.8 | 425.7 | 1,122 | 1,000 Hz |
| 64 | tanh | i8-portable | ram | 10000 | 438.4 | 105,210 | 442.2 | 442.4 | 106,166 | 442.5 | 425.7 | 1,130 | 1,000 Hz |
| 128 | gelu | f32-portable | flash | 1000 | 11,707.8 | 2,809,866 | 11,855.8 | 11,859.9 | 2,846,385 | 11,859.9 | — | 42 | <100 Hz |
| 128 | gelu | f32-portable | ram | 10000 | 672.5 | 161,412 | 678.8 | 682.0 | 163,680 | 682.4 | — | 733 | 500 Hz |
| 128 | relu | f32-portable | flash | 1000 | 11,242.9 | 2,698,284 | 11,246.5 | 11,247.1 | 2,699,297 | 11,247.1 | — | 44 | <100 Hz |
| 128 | relu | f32-portable | ram | 10000 | 471.2 | 113,093 | 475.0 | 475.1 | 114,012 | 475.1 | — | 1,053 | 1,000 Hz |
| 128 | sigmoid | f32-portable | flash | 1000 | 11,908.3 | 2,857,995 | 11,954.7 | 11,958.8 | 2,870,109 | 11,958.8 | — | 42 | <100 Hz |
| 128 | sigmoid | f32-portable | ram | 10000 | 800.7 | 192,160 | 804.7 | 805.4 | 193,296 | 806.8 | — | 621 | 500 Hz |
| 128 | tanh | f32-portable | flash | 1000 | 12,038.7 | 2,889,288 | 12,119.4 | 12,126.6 | 2,910,378 | 12,127.9 | — | 41 | <100 Hz |
| 128 | tanh | f32-portable | ram | 10000 | 847.4 | 203,370 | 856.9 | 858.9 | 206,135 | 859.2 | — | 582 | 500 Hz |
| 128 | gelu | i8-portable | flash | 10000 | 1,330.8 | 319,388 | 1,378.2 | 1,382.2 | 331,731 | 2,080.4 | 1,298.1 | 362 | 200 Hz |
| 128 | gelu | i8-portable | ram | 10000 | 1,271.4 | 305,137 | 1,275.4 | 1,275.5 | 306,130 | 1,275.7 | 1,258.6 | 392 | 200 Hz |
| 128 | relu | i8-portable | flash | 10000 | 1,272.5 | 305,389 | 1,288.3 | 1,292.5 | 310,201 | 1,694.4 | 1,259.7 | 387 | 200 Hz |
| 128 | relu | i8-portable | ram | 10000 | 1,272.4 | 305,387 | 1,276.4 | 1,276.7 | 306,409 | 1,276.9 | 1,259.6 | 392 | 200 Hz |
| 128 | sigmoid | i8-portable | flash | 10000 | 1,271.4 | 305,131 | 1,287.2 | 1,291.4 | 309,934 | 1,693.2 | 1,258.6 | 387 | 200 Hz |
| 128 | sigmoid | i8-portable | ram | 10000 | 1,271.4 | 305,128 | 1,275.3 | 1,275.6 | 306,152 | 1,275.7 | 1,258.6 | 392 | 200 Hz |
| 128 | tanh | i8-portable | flash | 10000 | 1,330.8 | 319,385 | 1,378.1 | 1,382.4 | 331,787 | 2,103.9 | 1,298.0 | 362 | 200 Hz |
| 128 | tanh | i8-portable | ram | 10000 | 1,271.4 | 305,138 | 1,275.4 | 1,275.6 | 306,144 | 1,275.7 | 1,258.6 | 392 | 200 Hz |
| 256 | gelu | f32-portable | flash | 1000 | 40,592.5 | 9,742,199 | 40,806.4 | 40,839.5 | 9,801,477 | 40,843.5 | — | 12 | <100 Hz |
| 256 | relu | f32-portable | flash | 1000 | 39,267.4 | 9,424,180 | 39,271.5 | 39,271.6 | 9,425,173 | 39,272.0 | — | 13 | <100 Hz |
| 256 | sigmoid | f32-portable | flash | 1000 | 41,218.1 | 9,892,340 | 41,263.2 | 41,267.4 | 9,904,184 | 41,267.7 | — | 12 | <100 Hz |
| 256 | tanh | f32-portable | flash | 1000 | 41,645.9 | 9,995,015 | 41,707.9 | 41,715.9 | 10,011,806 | 41,716.1 | — | 12 | <100 Hz |
| 256 | gelu | i8-portable | flash | 1000 | 14,383.9 | 3,452,130 | 14,408.3 | 14,412.0 | 3,458,891 | 14,414.6 | 14,351.1 | 35 | <100 Hz |
| 256 | gelu | i8-portable | ram | 3000 | 4,169.8 | 1,000,751 | 4,174.0 | 4,174.4 | 1,001,847 | 4,174.4 | 4,157.0 | 120 | 100 Hz |
| 256 | relu | i8-portable | flash | 1000 | 14,321.2 | 3,437,080 | 14,324.5 | 14,324.6 | 3,437,911 | 14,324.6 | 14,288.5 | 35 | <100 Hz |
| 256 | relu | i8-portable | ram | 3000 | 4,172.0 | 1,001,275 | 4,176.1 | 4,176.5 | 1,002,352 | 4,176.5 | 4,159.2 | 120 | 100 Hz |
| 256 | sigmoid | i8-portable | flash | 1000 | 14,401.3 | 3,456,318 | 14,419.7 | 14,423.5 | 3,461,645 | 14,423.5 | 14,368.5 | 35 | <100 Hz |
| 256 | sigmoid | i8-portable | ram | 3000 | 4,169.9 | 1,000,766 | 4,174.1 | 4,174.4 | 1,001,863 | 4,174.5 | 4,157.1 | 120 | 100 Hz |
| 256 | tanh | i8-portable | flash | 1000 | 14,386.8 | 3,452,830 | 14,409.7 | 14,415.1 | 3,459,613 | 14,415.6 | 14,353.8 | 35 | <100 Hz |
| 256 | tanh | i8-portable | ram | 3000 | 4,169.9 | 1,000,781 | 4,174.1 | 4,174.4 | 1,001,850 | 4,174.4 | 4,157.0 | 120 | 100 Hz |

Extra detail (min and the remaining cycle counts):

| H | act | kernel | placement | min us | min cycles | p99 cycles | max cycles |
|---|---|---|---|---:|---:|---:|---:|
| 64 | gelu | f32-portable | flash | 260.8 | 62,602 | 71,598 | 235,935 |
| 64 | gelu | f32-portable | ram | 249.0 | 59,766 | 61,534 | 62,792 |
| 64 | relu | f32-portable | flash | 150.3 | 36,084 | 39,866 | 175,110 |
| 64 | relu | f32-portable | ram | 150.3 | 36,084 | 37,003 | 37,024 |
| 64 | sigmoid | f32-portable | flash | 350.1 | 84,026 | 92,155 | 240,803 |
| 64 | sigmoid | f32-portable | ram | 308.8 | 74,109 | 76,317 | 77,054 |
| 64 | tanh | f32-portable | flash | 362.8 | 87,062 | 93,621 | 261,003 |
| 64 | tanh | f32-portable | ram | 327.3 | 78,550 | 83,018 | 83,517 |
| 64 | gelu | i8-portable | flash | 437.6 | 105,034 | 106,124 | 114,635 |
| 64 | gelu | i8-portable | ram | 437.6 | 105,034 | 106,121 | 106,194 |
| 64 | relu | i8-portable | flash | 438.2 | 105,175 | 106,262 | 119,527 |
| 64 | relu | i8-portable | ram | 438.2 | 105,175 | 106,260 | 106,331 |
| 64 | sigmoid | i8-portable | flash | 437.7 | 105,049 | 106,132 | 123,168 |
| 64 | sigmoid | i8-portable | ram | 437.7 | 105,049 | 106,131 | 106,197 |
| 64 | tanh | i8-portable | flash | 437.7 | 105,039 | 106,131 | 110,839 |
| 64 | tanh | i8-portable | ram | 437.7 | 105,039 | 106,131 | 106,196 |
| 128 | gelu | f32-portable | flash | 11,654.1 | 2,796,978 | 2,845,398 | 2,846,385 |
| 128 | gelu | f32-portable | ram | 668.0 | 160,321 | 162,916 | 163,771 |
| 128 | relu | f32-portable | flash | 11,242.6 | 2,698,230 | 2,699,166 | 2,699,297 |
| 128 | relu | f32-portable | ram | 470.6 | 112,948 | 113,992 | 114,032 |
| 128 | sigmoid | f32-portable | flash | 11,863.6 | 2,847,273 | 2,869,122 | 2,870,111 |
| 128 | sigmoid | f32-portable | ram | 791.3 | 189,908 | 193,126 | 193,639 |
| 128 | tanh | f32-portable | flash | 11,942.1 | 2,866,115 | 2,908,647 | 2,910,696 |
| 128 | tanh | f32-portable | ram | 829.1 | 198,993 | 205,653 | 206,202 |
| 128 | gelu | i8-portable | flash | 1,329.9 | 319,179 | 330,760 | 499,301 |
| 128 | gelu | i8-portable | ram | 1,270.6 | 304,946 | 306,086 | 306,170 |
| 128 | relu | i8-portable | flash | 1,271.5 | 305,167 | 309,193 | 406,662 |
| 128 | relu | i8-portable | ram | 1,271.5 | 305,168 | 306,342 | 306,458 |
| 128 | sigmoid | i8-portable | flash | 1,270.6 | 304,944 | 308,936 | 406,374 |
| 128 | sigmoid | i8-portable | ram | 1,270.6 | 304,943 | 306,074 | 306,165 |
| 128 | tanh | i8-portable | flash | 1,329.9 | 319,177 | 330,746 | 504,947 |
| 128 | tanh | i8-portable | ram | 1,270.6 | 304,935 | 306,094 | 306,169 |
| 256 | gelu | f32-portable | flash | 40,497.9 | 9,719,498 | 9,793,544 | 9,802,448 |
| 256 | relu | f32-portable | flash | 39,265.6 | 9,423,751 | 9,425,167 | 9,425,281 |
| 256 | sigmoid | f32-portable | flash | 41,172.7 | 9,881,453 | 9,903,176 | 9,904,252 |
| 256 | tanh | f32-portable | flash | 41,522.6 | 9,965,426 | 10,009,892 | 10,011,863 |
| 256 | gelu | i8-portable | flash | 14,349.7 | 3,443,926 | 3,457,999 | 3,459,497 |
| 256 | gelu | i8-portable | ram | 4,168.7 | 1,000,485 | 1,001,756 | 1,001,863 |
| 256 | relu | i8-portable | flash | 14,311.9 | 3,434,864 | 3,437,891 | 3,437,913 |
| 256 | relu | i8-portable | ram | 4,171.0 | 1,001,030 | 1,002,275 | 1,002,370 |
| 256 | sigmoid | i8-portable | flash | 14,370.0 | 3,448,794 | 3,460,732 | 3,461,645 |
| 256 | sigmoid | i8-portable | ram | 4,168.7 | 1,000,483 | 1,001,780 | 1,001,879 |
| 256 | tanh | i8-portable | flash | 14,356.0 | 3,445,449 | 3,458,320 | 3,459,742 |
| 256 | tanh | i8-portable | ram | 4,169.1 | 1,000,585 | 1,001,785 | 1,001,865 |

![Time per pass vs network width, by kernel and placement](plots/latency_vs_h.png)

Max safe loop rate = 0.5 / isolation p99.9 (a pass uses at most 50% of the loop period). Under a same-core interrupt divide by its slowdown in the next section. Configs with n < 1000 use the max instead of p99.9.

![Max safe loop rate per setup](plots/safe_rate.png)

## Disturbance inflation

p99.9 (and p50) under a periodic interrupt divided by the same config in isolation. `FLAG` = the ISR fired more than 5% away from rate x timed duration, so the disturbance was not what its label says.

| H | act | kernel | placement | rate Hz | body us | core | n | p50 us | p99.9 us | iso p99.9 us | p99.9 inflation | p50 inflation | fires/expected |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | gelu | f32-portable | flash | 10000 | 5 | other | 10000 | 266.6 | 316.4 | 312.3 | 1.01x | 1.02x | 1.000 |
| 64 | gelu | f32-portable | flash | 10000 | 5 | same | 10000 | 288.0 | 347.5 | 312.3 | 1.11x | 1.10x | 1.000 |
| 64 | gelu | f32-portable | flash | 50000 | 1 | same | 10000 | 342.2 | 407.9 | 312.3 | 1.31x | 1.31x | 1.000 |
| 64 | gelu | f32-portable | ram | 10000 | 5 | other | 10000 | 254.6 | 264.5 | 260.8 | 1.01x | 1.02x | 1.000 |
| 64 | gelu | f32-portable | ram | 10000 | 5 | same | 10000 | 275.9 | 287.1 | 260.8 | 1.10x | 1.10x | 1.000 |
| 64 | gelu | f32-portable | ram | 50000 | 1 | same | 10000 | 328.4 | 340.0 | 260.8 | 1.30x | 1.31x | 1.000 |
| 64 | relu | f32-portable | flash | 10000 | 5 | other | 10000 | 152.9 | 172.6 | 170.0 | 1.02x | 1.02x | 1.001 |
| 64 | relu | f32-portable | flash | 10000 | 5 | same | 10000 | 167.8 | 187.4 | 170.0 | 1.10x | 1.12x | 1.001 |
| 64 | relu | f32-portable | flash | 50000 | 1 | same | 10000 | 197.5 | 220.9 | 170.0 | 1.30x | 1.31x | 1.000 |
| 64 | relu | f32-portable | ram | 10000 | 5 | other | 10000 | 152.9 | 156.8 | 154.2 | 1.02x | 1.02x | 1.000 |
| 64 | relu | f32-portable | ram | 10000 | 5 | same | 10000 | 167.8 | 171.6 | 154.2 | 1.11x | 1.12x | 1.000 |
| 64 | relu | f32-portable | ram | 50000 | 1 | same | 10000 | 197.5 | 206.0 | 154.2 | 1.34x | 1.31x | 1.000 |
| 64 | sigmoid | f32-portable | flash | 10000 | 5 | other | 10000 | 365.2 | 401.7 | 396.3 | 1.01x | 1.01x | 1.000 |
| 64 | sigmoid | f32-portable | flash | 10000 | 5 | same | 10000 | 395.6 | 441.2 | 396.3 | 1.11x | 1.10x | 1.000 |
| 64 | sigmoid | f32-portable | flash | 50000 | 1 | same | 10000 | 468.1 | 510.8 | 396.3 | 1.29x | 1.30x | 1.000 |
| 64 | sigmoid | f32-portable | ram | 10000 | 5 | other | 10000 | 317.3 | 323.5 | 318.5 | 1.02x | 1.01x | 1.000 |
| 64 | sigmoid | f32-portable | ram | 10000 | 5 | same | 10000 | 343.2 | 354.3 | 318.5 | 1.11x | 1.10x | 1.000 |
| 64 | sigmoid | f32-portable | ram | 50000 | 1 | same | 10000 | 414.7 | 420.8 | 318.5 | 1.32x | 1.33x | 1.000 |
| 64 | tanh | f32-portable | flash | 10000 | 5 | other | 10000 | 378.7 | 402.3 | 398.5 | 1.01x | 1.01x | 1.000 |
| 64 | tanh | f32-portable | flash | 10000 | 5 | same | 10000 | 409.8 | 442.7 | 398.5 | 1.11x | 1.09x | 1.000 |
| 64 | tanh | f32-portable | flash | 50000 | 1 | same | 10000 | 489.7 | 516.8 | 398.5 | 1.30x | 1.31x | 1.000 |
| 64 | tanh | f32-portable | ram | 10000 | 5 | other | 10000 | 343.1 | 352.0 | 347.5 | 1.01x | 1.01x | 1.000 |
| 64 | tanh | f32-portable | ram | 10000 | 5 | same | 10000 | 372.5 | 381.4 | 347.5 | 1.10x | 1.10x | 1.000 |
| 64 | tanh | f32-portable | ram | 50000 | 1 | same | 10000 | 447.3 | 458.9 | 347.5 | 1.32x | 1.32x | 1.000 |
| 64 | gelu | i8-portable | flash | 10000 | 5 | other | 10000 | 440.5 | 445.1 | 442.4 | 1.01x | 1.00x | 1.000 |
| 64 | gelu | i8-portable | flash | 10000 | 5 | same | 10000 | 482.5 | 486.6 | 442.4 | 1.10x | 1.10x | 1.000 |
| 64 | gelu | i8-portable | flash | 50000 | 1 | same | 10000 | 575.3 | 579.8 | 442.4 | 1.31x | 1.31x | 1.000 |
| 64 | gelu | i8-portable | ram | 10000 | 5 | other | 10000 | 440.5 | 444.6 | 442.3 | 1.01x | 1.00x | 1.000 |
| 64 | gelu | i8-portable | ram | 10000 | 5 | same | 10000 | 481.9 | 485.9 | 442.3 | 1.10x | 1.10x | 1.000 |
| 64 | gelu | i8-portable | ram | 50000 | 1 | same | 10000 | 577.0 | 579.5 | 442.3 | 1.31x | 1.32x | 1.000 |
| 64 | relu | i8-portable | flash | 10000 | 5 | other | 10000 | 441.1 | 445.3 | 443.1 | 1.01x | 1.00x | 1.000 |
| 64 | relu | i8-portable | flash | 10000 | 5 | same | 10000 | 482.5 | 486.7 | 443.1 | 1.10x | 1.10x | 1.000 |
| 64 | relu | i8-portable | flash | 50000 | 1 | same | 10000 | 577.2 | 580.2 | 443.1 | 1.31x | 1.32x | 1.000 |
| 64 | relu | i8-portable | ram | 10000 | 5 | other | 10000 | 441.1 | 445.2 | 442.9 | 1.01x | 1.01x | 1.000 |
| 64 | relu | i8-portable | ram | 10000 | 5 | same | 10000 | 482.4 | 486.5 | 442.9 | 1.10x | 1.10x | 1.000 |
| 64 | relu | i8-portable | ram | 50000 | 1 | same | 10000 | 578.9 | 580.3 | 442.9 | 1.31x | 1.32x | 1.000 |
| 64 | sigmoid | i8-portable | flash | 10000 | 5 | other | 10000 | 440.5 | 445.0 | 442.5 | 1.01x | 1.00x | 1.000 |
| 64 | sigmoid | i8-portable | flash | 10000 | 5 | same | 10000 | 481.9 | 486.1 | 442.5 | 1.10x | 1.10x | 1.000 |
| 64 | sigmoid | i8-portable | flash | 50000 | 1 | same | 10000 | 578.3 | 579.9 | 442.5 | 1.31x | 1.32x | 1.000 |
| 64 | sigmoid | i8-portable | ram | 10000 | 5 | other | 10000 | 440.5 | 445.2 | 442.4 | 1.01x | 1.00x | 1.000 |
| 64 | sigmoid | i8-portable | ram | 10000 | 5 | same | 10000 | 481.9 | 485.9 | 442.4 | 1.10x | 1.10x | 1.000 |
| 64 | sigmoid | i8-portable | ram | 50000 | 1 | same | 10000 | 575.3 | 579.6 | 442.4 | 1.31x | 1.31x | 1.000 |
| 64 | tanh | i8-portable | flash | 10000 | 5 | other | 10000 | 440.5 | 444.9 | 445.7 | 1.00x | 1.00x | 1.000 |
| 64 | tanh | i8-portable | flash | 10000 | 5 | same | 10000 | 481.9 | 489.2 | 445.7 | 1.10x | 1.10x | 1.000 |
| 64 | tanh | i8-portable | flash | 50000 | 1 | same | 10000 | 576.7 | 580.2 | 445.7 | 1.30x | 1.32x | 1.000 |
| 64 | tanh | i8-portable | ram | 10000 | 5 | other | 10000 | 440.5 | 444.7 | 442.4 | 1.01x | 1.00x | 1.000 |
| 64 | tanh | i8-portable | ram | 10000 | 5 | same | 10000 | 482.0 | 486.1 | 442.4 | 1.10x | 1.10x | 1.000 |
| 64 | tanh | i8-portable | ram | 50000 | 1 | same | 10000 | 575.2 | 577.6 | 442.4 | 1.31x | 1.31x | 1.000 |
| 128 | gelu | f32-portable | flash | 10000 | 5 | other | 1000 | 11,733.6 | 11,887.1 | 11,859.9 | 1.00x | 1.00x | 1.000 |
| 128 | gelu | f32-portable | flash | 10000 | 5 | same | 1000 | 12,691.7 | 12,862.8 | 11,859.9 | 1.08x | 1.08x | 1.000 |
| 128 | gelu | f32-portable | flash | 50000 | 1 | same | 1000 | 13,964.0 | 14,151.7 | 11,859.9 | 1.19x | 1.19x | 1.000 |
| 128 | gelu | f32-portable | ram | 10000 | 5 | other | 10000 | 683.3 | 693.2 | 682.0 | 1.02x | 1.02x | 1.000 |
| 128 | gelu | f32-portable | ram | 10000 | 5 | same | 10000 | 735.7 | 751.5 | 682.0 | 1.10x | 1.09x | 1.000 |
| 128 | gelu | f32-portable | ram | 50000 | 1 | same | 10000 | 882.2 | 896.4 | 682.0 | 1.31x | 1.31x | 1.000 |
| 128 | relu | f32-portable | flash | 10000 | 5 | other | 1000 | 11,243.1 | 11,246.8 | 11,247.1 | 1.00x | 1.00x | 1.000 |
| 128 | relu | f32-portable | flash | 10000 | 5 | same | 1000 | 11,883.4 | 11,884.1 | 11,247.1 | 1.06x | 1.06x | 1.000 |
| 128 | relu | f32-portable | flash | 50000 | 1 | same | 1000 | 13,604.0 | 13,608.0 | 11,247.1 | 1.21x | 1.21x | 1.000 |
| 128 | relu | f32-portable | ram | 10000 | 5 | other | 10000 | 481.1 | 485.3 | 475.1 | 1.02x | 1.02x | 1.000 |
| 128 | relu | f32-portable | ram | 10000 | 5 | same | 10000 | 517.9 | 527.3 | 475.1 | 1.11x | 1.10x | 1.000 |
| 128 | relu | f32-portable | ram | 50000 | 1 | same | 10000 | 620.5 | 626.0 | 475.1 | 1.32x | 1.32x | 1.000 |
| 128 | sigmoid | f32-portable | flash | 10000 | 5 | other | 1000 | 11,924.5 | 11,979.3 | 11,958.8 | 1.00x | 1.00x | 1.000 |
| 128 | sigmoid | f32-portable | flash | 10000 | 5 | same | 1000 | 12,858.2 | 12,912.3 | 11,958.8 | 1.08x | 1.08x | 1.000 |
| 128 | sigmoid | f32-portable | flash | 50000 | 1 | same | 1000 | 14,065.8 | 14,131.7 | 11,958.8 | 1.18x | 1.18x | 1.000 |
| 128 | sigmoid | f32-portable | ram | 10000 | 5 | other | 10000 | 811.8 | 817.8 | 805.4 | 1.02x | 1.01x | 1.000 |
| 128 | sigmoid | f32-portable | ram | 10000 | 5 | same | 10000 | 879.9 | 885.6 | 805.4 | 1.10x | 1.10x | 1.000 |
| 128 | sigmoid | f32-portable | ram | 50000 | 1 | same | 10000 | 1,057.8 | 1,070.1 | 805.4 | 1.33x | 1.32x | 1.000 |
| 128 | tanh | f32-portable | flash | 10000 | 5 | other | 1000 | 12,047.4 | 12,138.6 | 12,126.6 | 1.00x | 1.00x | 1.000 |
| 128 | tanh | f32-portable | flash | 10000 | 5 | same | 1000 | 12,977.2 | 13,082.3 | 12,126.6 | 1.08x | 1.08x | 1.000 |
| 128 | tanh | f32-portable | flash | 50000 | 1 | same | 1000 | 14,179.9 | 14,279.9 | 12,126.6 | 1.18x | 1.18x | 1.000 |
| 128 | tanh | f32-portable | ram | 10000 | 5 | other | 10000 | 858.0 | 870.1 | 858.9 | 1.01x | 1.01x | 1.000 |
| 128 | tanh | f32-portable | ram | 10000 | 5 | same | 10000 | 928.9 | 947.1 | 858.9 | 1.10x | 1.10x | 1.000 |
| 128 | tanh | f32-portable | ram | 50000 | 1 | same | 10000 | 1,119.7 | 1,137.6 | 858.9 | 1.32x | 1.32x | 1.000 |
| 128 | gelu | i8-portable | flash | 10000 | 5 | other | 10000 | 1,334.7 | 1,386.8 | 1,382.2 | 1.00x | 1.00x | 1.000 |
| 128 | gelu | i8-portable | flash | 10000 | 5 | same | 10000 | 1,459.3 | 1,521.3 | 1,382.2 | 1.10x | 1.10x | 1.000 |
| 128 | gelu | i8-portable | flash | 50000 | 1 | same | 10000 | 1,733.8 | 1,799.5 | 1,382.2 | 1.30x | 1.30x | 1.000 |
| 128 | gelu | i8-portable | ram | 10000 | 5 | other | 10000 | 1,275.4 | 1,279.8 | 1,275.5 | 1.00x | 1.00x | 1.000 |
| 128 | gelu | i8-portable | ram | 10000 | 5 | same | 10000 | 1,393.5 | 1,397.5 | 1,275.5 | 1.10x | 1.10x | 1.000 |
| 128 | gelu | i8-portable | ram | 50000 | 1 | same | 10000 | 1,667.5 | 1,672.9 | 1,275.5 | 1.31x | 1.31x | 1.000 |
| 128 | relu | i8-portable | flash | 10000 | 5 | other | 10000 | 1,277.1 | 1,297.4 | 1,292.5 | 1.00x | 1.00x | 1.000 |
| 128 | relu | i8-portable | flash | 10000 | 5 | same | 10000 | 1,395.6 | 1,424.5 | 1,292.5 | 1.10x | 1.10x | 1.000 |
| 128 | relu | i8-portable | flash | 50000 | 1 | same | 10000 | 1,667.6 | 1,694.3 | 1,292.5 | 1.31x | 1.31x | 1.000 |
| 128 | relu | i8-portable | ram | 10000 | 5 | other | 10000 | 1,276.6 | 1,281.2 | 1,276.7 | 1.00x | 1.00x | 1.000 |
| 128 | relu | i8-portable | ram | 10000 | 5 | same | 10000 | 1,392.9 | 1,395.5 | 1,276.7 | 1.09x | 1.09x | 1.000 |
| 128 | relu | i8-portable | ram | 50000 | 1 | same | 10000 | 1,668.8 | 1,674.0 | 1,276.7 | 1.31x | 1.31x | 1.000 |
| 128 | sigmoid | i8-portable | flash | 10000 | 5 | other | 10000 | 1,275.4 | 1,295.6 | 1,291.4 | 1.00x | 1.00x | 1.000 |
| 128 | sigmoid | i8-portable | flash | 10000 | 5 | same | 10000 | 1,391.8 | 1,418.6 | 1,291.4 | 1.10x | 1.09x | 1.000 |
| 128 | sigmoid | i8-portable | flash | 50000 | 1 | same | 10000 | 1,663.8 | 1,693.3 | 1,291.4 | 1.31x | 1.31x | 1.000 |
| 128 | sigmoid | i8-portable | ram | 10000 | 5 | other | 10000 | 1,275.4 | 1,279.8 | 1,275.6 | 1.00x | 1.00x | 1.000 |
| 128 | sigmoid | i8-portable | ram | 10000 | 5 | same | 10000 | 1,393.4 | 1,397.6 | 1,275.6 | 1.10x | 1.10x | 1.000 |
| 128 | sigmoid | i8-portable | ram | 50000 | 1 | same | 10000 | 1,663.3 | 1,672.3 | 1,275.6 | 1.31x | 1.31x | 1.000 |
| 128 | tanh | i8-portable | flash | 10000 | 5 | other | 10000 | 1,334.6 | 1,386.6 | 1,382.4 | 1.00x | 1.00x | 1.000 |
| 128 | tanh | i8-portable | flash | 10000 | 5 | same | 10000 | 1,457.1 | 1,521.0 | 1,382.4 | 1.10x | 1.09x | 1.000 |
| 128 | tanh | i8-portable | flash | 50000 | 1 | same | 10000 | 1,735.3 | 1,800.6 | 1,382.4 | 1.30x | 1.30x | 1.000 |
| 128 | tanh | i8-portable | ram | 10000 | 5 | other | 10000 | 1,275.3 | 1,280.0 | 1,275.6 | 1.00x | 1.00x | 1.000 |
| 128 | tanh | i8-portable | ram | 10000 | 5 | same | 10000 | 1,393.5 | 1,397.6 | 1,275.6 | 1.10x | 1.10x | 1.000 |
| 128 | tanh | i8-portable | ram | 50000 | 1 | same | 10000 | 1,667.5 | 1,673.0 | 1,275.6 | 1.31x | 1.31x | 1.000 |
| 256 | gelu | f32-portable | flash | 10000 | 5 | other | 1000 | 40,633.7 | 40,880.6 | 40,839.5 | 1.00x | 1.00x | 1.000 |
| 256 | gelu | f32-portable | flash | 10000 | 5 | same | 1000 | 43,620.5 | 43,887.6 | 40,839.5 | 1.07x | 1.07x | 1.000 |
| 256 | gelu | f32-portable | flash | 50000 | 1 | same | 1000 | 48,767.8 | 49,075.8 | 40,839.5 | 1.20x | 1.20x | 1.000 |
| 256 | relu | f32-portable | flash | 10000 | 5 | other | 1000 | 39,408.0 | 39,411.2 | 39,271.6 | 1.00x | 1.00x | 1.000 |
| 256 | relu | f32-portable | flash | 10000 | 5 | same | 1000 | 41,662.9 | 41,671.1 | 39,271.6 | 1.06x | 1.06x | 1.000 |
| 256 | relu | f32-portable | flash | 50000 | 1 | same | 1000 | 47,684.0 | 47,688.2 | 39,271.6 | 1.21x | 1.21x | 1.000 |
| 256 | sigmoid | f32-portable | flash | 10000 | 5 | other | 1000 | 41,282.5 | 41,319.7 | 41,267.4 | 1.00x | 1.00x | 1.000 |
| 256 | sigmoid | f32-portable | flash | 10000 | 5 | same | 1000 | 44,421.8 | 44,491.7 | 41,267.4 | 1.08x | 1.08x | 1.000 |
| 256 | sigmoid | f32-portable | flash | 50000 | 1 | same | 1000 | 49,251.7 | 49,298.2 | 41,267.4 | 1.19x | 1.19x | 1.000 |
| 256 | tanh | f32-portable | flash | 10000 | 5 | other | 1000 | 41,684.0 | 41,748.6 | 41,715.9 | 1.00x | 1.00x | 1.000 |
| 256 | tanh | f32-portable | flash | 10000 | 5 | same | 1000 | 44,778.8 | 44,857.7 | 41,715.9 | 1.08x | 1.08x | 1.000 |
| 256 | tanh | f32-portable | flash | 50000 | 1 | same | 1000 | 49,699.9 | 49,784.0 | 41,715.9 | 1.19x | 1.19x | 1.000 |
| 256 | gelu | i8-portable | flash | 10000 | 5 | other | 1000 | 14,393.1 | 14,425.1 | 14,412.0 | 1.00x | 1.00x | 1.000 |
| 256 | gelu | i8-portable | flash | 10000 | 5 | same | 1000 | 15,512.2 | 15,549.3 | 14,412.0 | 1.08x | 1.08x | 1.000 |
| 256 | gelu | i8-portable | flash | 50000 | 1 | same | 1000 | 17,154.3 | 17,219.9 | 14,412.0 | 1.19x | 1.19x | 1.000 |
| 256 | gelu | i8-portable | ram | 10000 | 5 | other | 3000 | 4,176.9 | 4,181.4 | 4,174.4 | 1.00x | 1.00x | 1.000 |
| 256 | gelu | i8-portable | ram | 10000 | 5 | same | 3000 | 4,570.6 | 4,575.1 | 4,174.4 | 1.10x | 1.10x | 1.000 |
| 256 | gelu | i8-portable | ram | 50000 | 1 | same | 3000 | 5,453.0 | 5,456.2 | 4,174.4 | 1.31x | 1.31x | 1.000 |
| 256 | relu | i8-portable | flash | 10000 | 5 | other | 1000 | 14,322.5 | 14,330.1 | 14,324.6 | 1.00x | 1.00x | 1.000 |
| 256 | relu | i8-portable | flash | 10000 | 5 | same | 1000 | 15,457.6 | 15,476.1 | 14,324.6 | 1.08x | 1.08x | 1.000 |
| 256 | relu | i8-portable | flash | 50000 | 1 | same | 1000 | 17,039.9 | 17,054.4 | 14,324.6 | 1.19x | 1.19x | 1.000 |
| 256 | relu | i8-portable | ram | 10000 | 5 | other | 3000 | 4,179.5 | 4,184.2 | 4,176.5 | 1.00x | 1.00x | 1.000 |
| 256 | relu | i8-portable | ram | 10000 | 5 | same | 3000 | 4,566.4 | 4,569.4 | 4,176.5 | 1.09x | 1.09x | 1.000 |
| 256 | relu | i8-portable | ram | 50000 | 1 | same | 3000 | 5,457.5 | 5,473.4 | 4,176.5 | 1.31x | 1.31x | 1.000 |
| 256 | sigmoid | i8-portable | flash | 10000 | 5 | other | 1000 | 14,409.1 | 14,435.8 | 14,423.5 | 1.00x | 1.00x | 1.000 |
| 256 | sigmoid | i8-portable | flash | 10000 | 5 | same | 1000 | 15,499.0 | 15,537.0 | 14,423.5 | 1.08x | 1.08x | 1.000 |
| 256 | sigmoid | i8-portable | flash | 50000 | 1 | same | 1000 | 17,165.4 | 17,208.8 | 14,423.5 | 1.19x | 1.19x | 1.000 |
| 256 | sigmoid | i8-portable | ram | 10000 | 5 | other | 3000 | 4,177.2 | 4,181.9 | 4,174.4 | 1.00x | 1.00x | 1.000 |
| 256 | sigmoid | i8-portable | ram | 10000 | 5 | same | 3000 | 4,574.3 | 4,578.8 | 4,174.4 | 1.10x | 1.10x | 1.000 |
| 256 | sigmoid | i8-portable | ram | 50000 | 1 | same | 3000 | 5,455.1 | 5,471.8 | 4,174.4 | 1.31x | 1.31x | 1.000 |
| 256 | tanh | i8-portable | flash | 10000 | 5 | other | 1000 | 14,394.4 | 14,424.4 | 14,415.1 | 1.00x | 1.00x | 1.000 |
| 256 | tanh | i8-portable | flash | 10000 | 5 | same | 1000 | 15,526.3 | 15,565.1 | 14,415.1 | 1.08x | 1.08x | 1.000 |
| 256 | tanh | i8-portable | flash | 50000 | 1 | same | 1000 | 17,239.9 | 17,288.8 | 14,415.1 | 1.20x | 1.20x | 1.000 |
| 256 | tanh | i8-portable | ram | 10000 | 5 | other | 3000 | 4,179.5 | 4,184.7 | 4,174.4 | 1.00x | 1.00x | 1.000 |
| 256 | tanh | i8-portable | ram | 10000 | 5 | same | 3000 | 4,570.8 | 4,575.2 | 4,174.4 | 1.10x | 1.10x | 1.000 |
| 256 | tanh | i8-portable | ram | 50000 | 1 | same | 3000 | 5,455.3 | 5,472.6 | 4,174.4 | 1.31x | 1.31x | 1.000 |

![Slowdown from periodic interrupts](plots/inflation.png)

## int8 vs float (isolation, e2e p50)

Speedup = f32-portable e2e p50 / int8 e2e p50, same H, activation and placement. e2e includes input quantize and output dequantize. Error is int8 device output vs the float reference on the CHECK inputs (max abs; relative RMS).

| H | act | kernel | placement | f32 p50 us | int8 p50 us | speedup | int8 kern p50 us | max abs err | rel rms err |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 64 | gelu | i8-portable | flash | 261.8 | 438.4 | 0.60x | 425.7 | 0.0045 | 0.0196 |
| 64 | gelu | i8-portable | ram | 249.8 | 438.4 | 0.57x | 425.7 | 0.0045 | 0.0196 |
| 64 | relu | i8-portable | flash | 150.3 | 438.9 | 0.34x | 426.3 | 0.0044 | 0.0131 |
| 64 | relu | i8-portable | ram | 150.3 | 438.9 | 0.34x | 426.2 | 0.0044 | 0.0131 |
| 64 | sigmoid | i8-portable | flash | 360.4 | 438.4 | 0.82x | 425.7 | 0.0040 | 0.0052 |
| 64 | sigmoid | i8-portable | ram | 313.0 | 438.4 | 0.71x | 425.7 | 0.0040 | 0.0052 |
| 64 | tanh | i8-portable | flash | 374.4 | 438.4 | 0.85x | 425.7 | 0.0108 | 0.0180 |
| 64 | tanh | i8-portable | ram | 338.7 | 438.4 | 0.77x | 425.7 | 0.0108 | 0.0180 |
| 128 | gelu | i8-portable | flash | 11,707.8 | 1,330.8 | 8.80x | 1,298.1 | 0.0051 | 0.0172 |
| 128 | gelu | i8-portable | ram | 672.5 | 1,271.4 | 0.53x | 1,258.6 | 0.0051 | 0.0172 |
| 128 | relu | i8-portable | flash | 11,242.9 | 1,272.5 | 8.84x | 1,259.7 | 0.0040 | 0.0142 |
| 128 | relu | i8-portable | ram | 471.2 | 1,272.4 | 0.37x | 1,259.6 | 0.0040 | 0.0142 |
| 128 | sigmoid | i8-portable | flash | 11,908.3 | 1,271.4 | 9.37x | 1,258.6 | 0.0056 | 0.0106 |
| 128 | sigmoid | i8-portable | ram | 800.7 | 1,271.4 | 0.63x | 1,258.6 | 0.0056 | 0.0106 |
| 128 | tanh | i8-portable | flash | 12,038.7 | 1,330.8 | 9.05x | 1,298.0 | 0.0102 | 0.0191 |
| 128 | tanh | i8-portable | ram | 847.4 | 1,271.4 | 0.67x | 1,258.6 | 0.0102 | 0.0191 |
| 256 | gelu | i8-portable | flash | 40,592.5 | 14,383.9 | 2.82x | 14,351.1 | 0.0040 | 0.0183 |
| 256 | relu | i8-portable | flash | 39,267.4 | 14,321.2 | 2.74x | 14,288.5 | 0.0035 | 0.0124 |
| 256 | sigmoid | i8-portable | flash | 41,218.1 | 14,401.3 | 2.86x | 14,368.5 | 0.0036 | 0.0037 |
| 256 | tanh | i8-portable | flash | 41,645.9 | 14,386.8 | 2.89x | 14,353.8 | 0.0100 | 0.0228 |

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
| 256 | relu | f32-portable | ram | 10000 | 5 | other | 305,184 | 110,512 |
| 256 | relu | f32-portable | ram | 50000 | 1 | same | 305,184 | 110,512 |
| 256 | gelu | f32-portable | ram | 10000 | 5 | same | 305,184 | 110,512 |
| 256 | gelu | f32-portable | ram | 10000 | 5 | other | 305,184 | 110,512 |
| 256 | gelu | f32-portable | ram | 50000 | 1 | same | 305,184 | 110,512 |
| 256 | sigmoid | f32-portable | ram | 10000 | 5 | same | 305,184 | 110,512 |
| 256 | sigmoid | f32-portable | ram | 10000 | 5 | other | 305,184 | 110,512 |
| 256 | sigmoid | f32-portable | ram | 50000 | 1 | same | 305,184 | 110,512 |
| 256 | tanh | f32-portable | ram | 10000 | 5 | same | 305,184 | 110,512 |
| 256 | tanh | f32-portable | ram | 10000 | 5 | other | 305,184 | 110,512 |
| 256 | tanh | f32-portable | ram | 50000 | 1 | same | 305,184 | 110,512 |

