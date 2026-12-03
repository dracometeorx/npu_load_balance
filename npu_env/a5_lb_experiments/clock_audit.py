"""Read the physical AICore clock using the DSMI calls used by npu-smi."""
import ctypes as c
import os
import time


class CoreClock(c.Structure):
    _fields_ = [("rated", c.c_uint), ("current", c.c_uint)]


class Clock:
    def __init__(self):
        self.card = int(os.environ["NPU_PREFLIGHT_DEVICE"])
        self.lib = c.CDLL("/usr/local/Ascend/driver/lib64/driver/libdrvdsmi_host.so")
        self.logical = c.c_uint()
        rc = self.lib.dsmi_get_logicid_from_phyid(self.card, c.byref(self.logical))
        physical = c.c_uint()
        inverse = self.lib.dsmi_get_phyid_from_logicid(self.logical, c.byref(physical))
        if rc or inverse or physical.value != self.card:
            raise RuntimeError(f"DSMI mapping for card {self.card}: {rc}, {inverse}, {physical.value}")

    def read(self):
        freq = CoreClock()
        rc = self.lib.dsmi_get_aicore_info(self.logical, c.byref(freq))
        return dict(physical_card=self.card, logical_driver_id=self.logical.value,
                    time_ns=time.time_ns(), status=rc, rated_mhz=freq.rated, current_mhz=freq.current)


def sample_file(path):
    """Separate CPU process. Each row is a read of the selected physical card."""
    import csv
    import signal
    running = True
    def stop(*_):
        nonlocal running
        running = False
    signal.signal(signal.SIGTERM, stop)
    clock = Clock()
    with open(path,"w",buffering=1) as f:
        writer = csv.writer(f)
        writer.writerow(("begin_ns","end_ns","physical_card","status","current_mhz"))
        while running:
            begin = time.time_ns()
            r = clock.read()
            writer.writerow((begin,r["time_ns"],clock.card,r["status"],r["current_mhz"]))
            time.sleep(.0005)


if __name__=="__main__":
    import sys
    sample_file(sys.argv[1])
