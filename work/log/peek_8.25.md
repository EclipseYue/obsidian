10:56:46 heiling@node-8-69:~ 
      ▶  $ PEEK_DIR=/usr/local/chipltech/cl_tools/CsrAccess
  for device_id in {0..7}; do
    echo "===== device ${device_id} XYS0 ====="
    sudo "PEEK_DIR/peek_stuck.shdevice_id"
    
    echo "===== device ${device_id} XYS1 ====="
    sudo "$PEEK_DIR/peek_stuck.sh" -t "$device_id" -x
  done 2>&1 | tee /tmp/peek-all-devices.log
===== device 0 XYS0 =====
[sudo] password for heiling: 
sudo: PEEK_DIR/peek_stuck.shdevice_id: command not found
===== device 0 XYS1 =====
try to peek device:0, xys:1
peek_tool: /usr/local/chipltech/cl_tools/CsrAccess/peek_stuck.bin
find usb dev:ttyUSB1
find usb dev:ttyUSB0
successfully find usb in /dev 
successfully find DLC : 16:00.0
try to peek tpu_id: 0, xys1, /dev/ttyUSB0, /sys/devices/virtual/chipltech/cltech0
get argv number:5
get argv start ptr:214, aligned with 4 bytes
get first argument value(DLCMEM pointer):35, aligned with 4 bytes
get the whole arguments size from DLCMEM :148, aligned with 4 bytes
invalid kernel data: size mismatch
get kernel idx in queue:0

try to peek pc status: 
Info: type = STATUS, xys = XYS1, pop = NO 

pc = 2310 npc = 2311
run_state = Halted

Scalar Errors:

Vector Program Errors:

Vector Fatal Errors:
===== device 1 XYS0 =====
sudo: PEEK_DIR/peek_stuck.shdevice_id: command not found
===== device 1 XYS1 =====
try to peek device:1, xys:1
peek_tool: /usr/local/chipltech/cl_tools/CsrAccess/peek_stuck.bin
find usb dev:ttyUSB1
find usb dev:ttyUSB0
successfully find usb in /dev 
successfully find DLC : 16:00.0
try to peek tpu_id: 1, xys1, /dev/ttyUSB0, /sys/devices/virtual/chipltech/cltech1
get argv number:6
get argv start ptr:189, aligned with 4 bytes
get first argument value(DLCMEM pointer):35, aligned with 4 bytes
get the whole arguments size from DLCMEM :148, aligned with 4 bytes
─────────────────────────────────────────────────────────────────────────────────── custom_mm_ah_1792_rhsT_bf16_col_major nbytes=592
DLCTensor[1]:
   0: addr=0x1ed28004  shape=[2048, 6400, 1, 1, 1]  stride=[1, 2048, 13107200, 13107200, 13107200]  offset=0  dim0,1=2048,6400  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCTensor[1]:
   0: addr=0x18f8004  shape=[2048, 6144, 1, 1, 1]  stride=[1, 2048, 12582912, 12582912, 12582912]  offset=0  dim0,1=2048,6144  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCTensor[1]:
   0: addr=0x1e7fc004  shape=[6144, 6400, 1, 1, 1]  stride=[1, 6144, 39321600, 39321600, 39321600]  offset=0  dim0,1=6144,6400  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCScalar[3]:
   0: value = 1792  dtype = DLCInt32
   1: value = 256  dtype = DLCInt32
   2: value = 1536  dtype = DLCInt32
DLCScalar[1]:
   0: value = 1  dtype = DLCInt32
DLCUInt8[0]:
─────────────────────────────────────────────────────────────────────────────────── 

get kernel idx in queue:0

try to peek pc status: 
Info: type = STATUS, xys = XYS1, pop = NO 

pc = 115 npc = 116
run_state = Halted

Scalar Errors:

Vector Program Errors:

Vector Fatal Errors:
===== device 2 XYS0 =====
sudo: PEEK_DIR/peek_stuck.shdevice_id: command not found
===== device 2 XYS1 =====
try to peek device:2, xys:1
peek_tool: /usr/local/chipltech/cl_tools/CsrAccess/peek_stuck.bin
find usb dev:ttyUSB1
find usb dev:ttyUSB0
successfully find usb in /dev 
successfully find DLC : 16:00.0
try to peek tpu_id: 2, xys1, /dev/ttyUSB0, /sys/devices/virtual/chipltech/cltech2
get argv number:6
get argv start ptr:189, aligned with 4 bytes
get first argument value(DLCMEM pointer):35, aligned with 4 bytes
get the whole arguments size from DLCMEM :148, aligned with 4 bytes
─────────────────────────────────────────────────────────────────────────────────── custom_mm_ah_1792_rhsT_bf16_col_major nbytes=592
DLCTensor[1]:
   0: addr=0x1ed28004  shape=[2048, 6400, 1, 1, 1]  stride=[1, 2048, 13107200, 13107200, 13107200]  offset=0  dim0,1=2048,6400  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCTensor[1]:
   0: addr=0x18f8004  shape=[2048, 6144, 1, 1, 1]  stride=[1, 2048, 12582912, 12582912, 12582912]  offset=0  dim0,1=2048,6144  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCTensor[1]:
   0: addr=0x1e7fc004  shape=[6144, 6400, 1, 1, 1]  stride=[1, 6144, 39321600, 39321600, 39321600]  offset=0  dim0,1=6144,6400  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCScalar[3]:
   0: value = 1792  dtype = DLCInt32
   1: value = 256  dtype = DLCInt32
   2: value = 1536  dtype = DLCInt32
DLCScalar[1]:
   0: value = 1  dtype = DLCInt32
DLCUInt8[0]:
─────────────────────────────────────────────────────────────────────────────────── 

get kernel idx in queue:0

try to peek pc status: 
Info: type = STATUS, xys = XYS1, pop = NO 

pc = 115 npc = 116
run_state = Halted

Scalar Errors:

Vector Program Errors:

Vector Fatal Errors:
===== device 3 XYS0 =====
sudo: PEEK_DIR/peek_stuck.shdevice_id: command not found
===== device 3 XYS1 =====
try to peek device:3, xys:1
peek_tool: /usr/local/chipltech/cl_tools/CsrAccess/peek_stuck.bin
find usb dev:ttyUSB1
find usb dev:ttyUSB0
successfully find usb in /dev 
successfully find DLC : 16:00.0
try to peek tpu_id: 3, xys1, /dev/ttyUSB0, /sys/devices/virtual/chipltech/cltech3
get argv number:6
get argv start ptr:189, aligned with 4 bytes
get first argument value(DLCMEM pointer):35, aligned with 4 bytes
get the whole arguments size from DLCMEM :148, aligned with 4 bytes
─────────────────────────────────────────────────────────────────────────────────── custom_mm_ah_1792_rhsT_bf16_col_major nbytes=592
DLCTensor[1]:
   0: addr=0x1ed28004  shape=[2048, 6400, 1, 1, 1]  stride=[1, 2048, 13107200, 13107200, 13107200]  offset=0  dim0,1=2048,6400  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCTensor[1]:
   0: addr=0x18f8004  shape=[2048, 6144, 1, 1, 1]  stride=[1, 2048, 12582912, 12582912, 12582912]  offset=0  dim0,1=2048,6144  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCTensor[1]:
   0: addr=0x1e7fc004  shape=[6144, 6400, 1, 1, 1]  stride=[1, 6144, 39321600, 39321600, 39321600]  offset=0  dim0,1=6144,6400  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCScalar[3]:
   0: value = 1792  dtype = DLCInt32
   1: value = 256  dtype = DLCInt32
   2: value = 1536  dtype = DLCInt32
DLCScalar[1]:
   0: value = 1  dtype = DLCInt32
DLCUInt8[0]:
─────────────────────────────────────────────────────────────────────────────────── 

get kernel idx in queue:0

try to peek pc status: 
Info: type = STATUS, xys = XYS1, pop = NO 

pc = 115 npc = 116
run_state = Halted

Scalar Errors:

Vector Program Errors:

Vector Fatal Errors:
===== device 4 XYS0 =====
sudo: PEEK_DIR/peek_stuck.shdevice_id: command not found
===== device 4 XYS1 =====
try to peek device:4, xys:1
peek_tool: /usr/local/chipltech/cl_tools/CsrAccess/peek_stuck.bin
find usb dev:ttyUSB1
find usb dev:ttyUSB0
successfully find usb in /dev 
successfully find DLC : 16:00.0
try to peek tpu_id: 4, xys1, /dev/ttyUSB1, /sys/devices/virtual/chipltech/cltech4
get argv number:6
get argv start ptr:189, aligned with 4 bytes
get first argument value(DLCMEM pointer):35, aligned with 4 bytes
get the whole arguments size from DLCMEM :148, aligned with 4 bytes
─────────────────────────────────────────────────────────────────────────────────── custom_mm_ah_1792_rhsT_bf16_col_major nbytes=592
DLCTensor[1]:
   0: addr=0x1ed28004  shape=[2048, 6400, 1, 1, 1]  stride=[1, 2048, 13107200, 13107200, 13107200]  offset=0  dim0,1=2048,6400  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCTensor[1]:
   0: addr=0x18f8004  shape=[2048, 6144, 1, 1, 1]  stride=[1, 2048, 12582912, 12582912, 12582912]  offset=0  dim0,1=2048,6144  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCTensor[1]:
   0: addr=0x1e7fc004  shape=[6144, 6400, 1, 1, 1]  stride=[1, 6144, 39321600, 39321600, 39321600]  offset=0  dim0,1=6144,6400  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCScalar[3]:
   0: value = 1792  dtype = DLCInt32
   1: value = 256  dtype = DLCInt32
   2: value = 1536  dtype = DLCInt32
DLCScalar[1]:
   0: value = 1  dtype = DLCInt32
DLCUInt8[0]:
─────────────────────────────────────────────────────────────────────────────────── 

get kernel idx in queue:0

try to peek pc status: 
Info: type = STATUS, xys = XYS1, pop = NO 

pc = 115 npc = 116
run_state = Halted

Scalar Errors:

Vector Program Errors:

Vector Fatal Errors:
===== device 5 XYS0 =====
sudo: PEEK_DIR/peek_stuck.shdevice_id: command not found
===== device 5 XYS1 =====
try to peek device:5, xys:1
peek_tool: /usr/local/chipltech/cl_tools/CsrAccess/peek_stuck.bin
find usb dev:ttyUSB1
find usb dev:ttyUSB0
successfully find usb in /dev 
successfully find DLC : 16:00.0
try to peek tpu_id: 5, xys1, /dev/ttyUSB1, /sys/devices/virtual/chipltech/cltech5
get argv number:6
get argv start ptr:189, aligned with 4 bytes
get first argument value(DLCMEM pointer):35, aligned with 4 bytes
get the whole arguments size from DLCMEM :148, aligned with 4 bytes
─────────────────────────────────────────────────────────────────────────────────── custom_mm_ah_1792_rhsT_bf16_col_major nbytes=592
DLCTensor[1]:
   0: addr=0x1ed28004  shape=[2048, 6400, 1, 1, 1]  stride=[1, 2048, 13107200, 13107200, 13107200]  offset=0  dim0,1=2048,6400  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCTensor[1]:
   0: addr=0x18f8004  shape=[2048, 6144, 1, 1, 1]  stride=[1, 2048, 12582912, 12582912, 12582912]  offset=0  dim0,1=2048,6144  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCTensor[1]:
   0: addr=0x1e7fc004  shape=[6144, 6400, 1, 1, 1]  stride=[1, 6144, 39321600, 39321600, 39321600]  offset=0  dim0,1=6144,6400  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCScalar[3]:
   0: value = 1792  dtype = DLCInt32
   1: value = 256  dtype = DLCInt32
   2: value = 1536  dtype = DLCInt32
DLCScalar[1]:
   0: value = 1  dtype = DLCInt32
DLCUInt8[0]:
─────────────────────────────────────────────────────────────────────────────────── 

get kernel idx in queue:0

try to peek pc status: 
Info: type = STATUS, xys = XYS1, pop = NO 

pc = 115 npc = 116
run_state = Halted

Scalar Errors:

Vector Program Errors:

Vector Fatal Errors:
===== device 6 XYS0 =====
sudo: PEEK_DIR/peek_stuck.shdevice_id: command not found
===== device 6 XYS1 =====
try to peek device:6, xys:1
peek_tool: /usr/local/chipltech/cl_tools/CsrAccess/peek_stuck.bin
find usb dev:ttyUSB1
find usb dev:ttyUSB0
successfully find usb in /dev 
successfully find DLC : 16:00.0
try to peek tpu_id: 6, xys1, /dev/ttyUSB1, /sys/devices/virtual/chipltech/cltech6
get argv number:6
get argv start ptr:189, aligned with 4 bytes
get first argument value(DLCMEM pointer):35, aligned with 4 bytes
get the whole arguments size from DLCMEM :148, aligned with 4 bytes
─────────────────────────────────────────────────────────────────────────────────── custom_mm_ah_1792_rhsT_bf16_col_major nbytes=592
DLCTensor[1]:
   0: addr=0x1ed28004  shape=[2048, 6400, 1, 1, 1]  stride=[1, 2048, 13107200, 13107200, 13107200]  offset=0  dim0,1=2048,6400  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCTensor[1]:
   0: addr=0x18f8004  shape=[2048, 6144, 1, 1, 1]  stride=[1, 2048, 12582912, 12582912, 12582912]  offset=0  dim0,1=2048,6144  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCTensor[1]:
   0: addr=0x1e7fc004  shape=[6144, 6400, 1, 1, 1]  stride=[1, 6144, 39321600, 39321600, 39321600]  offset=0  dim0,1=6144,6400  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCScalar[3]:
   0: value = 1792  dtype = DLCInt32
   1: value = 256  dtype = DLCInt32
   2: value = 1536  dtype = DLCInt32
DLCScalar[1]:
   0: value = 1  dtype = DLCInt32
DLCUInt8[0]:
─────────────────────────────────────────────────────────────────────────────────── 

get kernel idx in queue:0

try to peek pc status: 
Info: type = STATUS, xys = XYS1, pop = NO 

pc = 115 npc = 116
run_state = Halted

Scalar Errors:

Vector Program Errors:

Vector Fatal Errors:
===== device 7 XYS0 =====
sudo: PEEK_DIR/peek_stuck.shdevice_id: command not found
===== device 7 XYS1 =====
try to peek device:7, xys:1
peek_tool: /usr/local/chipltech/cl_tools/CsrAccess/peek_stuck.bin
find usb dev:ttyUSB1
find usb dev:ttyUSB0
successfully find usb in /dev 
successfully find DLC : 16:00.0
try to peek tpu_id: 7, xys1, /dev/ttyUSB1, /sys/devices/virtual/chipltech/cltech7
get argv number:6
get argv start ptr:189, aligned with 4 bytes
get first argument value(DLCMEM pointer):35, aligned with 4 bytes
get the whole arguments size from DLCMEM :148, aligned with 4 bytes
─────────────────────────────────────────────────────────────────────────────────── custom_mm_ah_1792_rhsT_bf16_col_major nbytes=592
DLCTensor[1]:
   0: addr=0x1ed28004  shape=[2048, 6400, 1, 1, 1]  stride=[1, 2048, 13107200, 13107200, 13107200]  offset=0  dim0,1=2048,6400  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCTensor[1]:
   0: addr=0x18f8004  shape=[2048, 6144, 1, 1, 1]  stride=[1, 2048, 12582912, 12582912, 12582912]  offset=0  dim0,1=2048,6144  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCTensor[1]:
   0: addr=0x1e7fc004  shape=[6144, 6400, 1, 1, 1]  stride=[1, 6144, 39321600, 39321600, 39321600]  offset=0  dim0,1=6144,6400  padding_bytes=0  dtype=DLCBF16  layout=2  format=0
DLCScalar[3]:
   0: value = 1792  dtype = DLCInt32
   1: value = 256  dtype = DLCInt32
   2: value = 1536  dtype = DLCInt32
DLCScalar[1]:
   0: value = 1  dtype = DLCInt32
DLCUInt8[0]:
─────────────────────────────────────────────────────────────────────────────────── 

get kernel idx in queue:0

try to peek pc status: 
Info: type = STATUS, xys = XYS1, pop = NO 

pc = 115 npc = 116
run_state = Halted

Scalar Errors:

Vector Program Errors:

Vector Fatal Errors: