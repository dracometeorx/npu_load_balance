"""CPU-only checks of device eligibility and temperature-based preference."""
import unittest
from run_npu import available_devices


def snapshot(cards, processes=()):
    lines=[]
    for card, temp, health, util, memory in cards:
        lines += [f"| {card} | Ascend950PR | {health} | 220.0 {temp} 0 / 0 |",
                  f"| | | 0000:0D:00.0 | {util} 0 / 0 {memory} / 131072 |"]
    lines += ["| NPU ID | Process id | Process name | Process memory(MB) |"]
    for card, *_ in cards:
        lines.append(f"| {card} | 1234 | python | 500 |" if card in processes else
                     f"| No running processes found in NPU {card} |")
    return "\n".join(lines)


class AvailabilityTests(unittest.TestCase):
    def test_prefers_coolest_eligible_card_with_stable_ties(self):
        data=snapshot([(0,99,"OK",0,5400),(2,60,"OK",0,5400),
                       (1,60,"OK",0,5400)])
        self.assertEqual(available_devices(data),[1,2,0])

    def test_cold_but_occupied_unhealthy_active_or_high_memory_is_excluded(self):
        data=snapshot([(0,40,"OK",0,5400),(1,41,"Alarm",0,5400),
                       (2,42,"OK",1,5400),(3,43,"OK",0,20000),
                       (4,90,"OK",0,5400)],processes=(0,))
        self.assertEqual(available_devices(data),[4])

    def test_all_occupied_returns_empty(self):
        self.assertEqual(available_devices(snapshot([(0,60,"OK",0,5400)],(0,))),[])

    def test_missing_process_evidence_is_rejected(self):
        data=snapshot([(0,60,"OK",0,5400)]).splitlines()
        with self.assertRaises(ValueError):available_devices("\n".join(data[:-1]))

    def test_unknown_temperature_is_rejected(self):
        with self.assertRaises(ValueError):
            available_devices(snapshot([(0,"N/A","OK",0,5400)]))

    def test_malformed_metrics_are_rejected(self):
        data=snapshot([(0,60,"OK",0,5400)]).replace('5400 / 131072','unknown')
        with self.assertRaises(ValueError):available_devices(data)


if __name__ == "__main__":
    unittest.main()
