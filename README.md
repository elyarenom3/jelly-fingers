# Jelly Fingers

A soft gelatin fingertip for a robot gripper. It senses where it is pressed and how hard, and the gel heals after a cut. I want to find out how much of its accuracy returns once a cut has healed, and how many new presses it takes to recover the rest.

**Status, 3 December 2026:** the parts are printed, the electronics read all 28 electrode pairs correctly on a resistor test ring, and I have cast eight fingertips (F01 to F08). I have no press data yet, so there are no results here.

## How it works

The gel conducts electricity through dissolved salt. Its resistance changes when it stretches but barely changes when it is squeezed, so each fingertip has a thin skin over an air pocket. Pressing the skin stretches it.

Eight steel bolts around the skin act as electrodes. An Arduino Nano R4 drives them two at a time and reads the voltage at all eight, which gives 224 numbers per frame. A small neural network turns each frame into a contact position and a force. A load cell under the fingertip measures the true force for training.

The fingertip fits the gripper of a Waveshare RoArm-M3-S arm. I can also press it by hand, through a printed template, without the arm.

## Try it without hardware

```
pip install numpy scipy matplotlib pyserial torch

python simulate_pad.py --make 300 --stage fresh --out sim_F00.csv
python simulate_pad.py --make 300 --stage healed --out sim_F00.csv
python train.py fit sim_F00.csv --stage fresh --save base_sim.pt
python train.py test sim_F00.csv --stage healed --model base_sim.pt
python analyze.py heatmap pred_base_sim.csv
```

This simulates presses on a fresh and a healed fingertip, trains the model, and draws a touch map. The simulated presses are much simpler than real ones, so I use them only to test the code. The errors they give say nothing about the real fingertip.

## Run it on a real fingertip

The wiring is listed at the top of [jelly_readout.ino](jelly_readout/jelly_readout.ino). With that sketch on the Arduino, and `PORT` replaced by its serial port:

```
python collect.py ports                        # list the serial ports
python jf_ring_check.py --port PORT            # check the wiring with the resistor ring plugged in
python collect.py scale --dev PORT             # calibrate the load cell
python collect.py hand --dev PORT --finger F01 --stage fresh --rounds 20
python analyze.py check presses_F01.csv
python train.py fit presses_F01.csv --stage fresh --save base_F01.pt
python analyze.py heatmap pred_base_F01.csv
```

The commands for the arm, the drift log and the grasp test are at the top of [collect.py](collect.py).

## Planned experiments

1. **Calibration.** How accurately does the fingertip report position and force?
2. **Cut, heal, recalibrate.** I cut the skin, let it heal for 48 hours, and measure the error against the number of new presses used to retrain.
3. **Fragile objects.** Does stopping at first touch break fewer crisps, raspberries and cheese puffs?
4. **Drift.** How far do the readings move over a week as temperature and humidity change?

The grasp trials in experiment 3 are logged by condition number:

| Condition | Fingertip | Gripper stops |
|---|---|---|
| 1 | Rigid dummy pad | After closing a fixed amount |
| 2 | Gel | After closing a fixed amount |
| 3 | Gel | When the gripper motor's load changes |
| 4 | Gel | When the gel senses touch |
| 5 | Gel, cut and healed | When the gel senses touch |

## Files

| File | What it does |
|---|---|
| [jelly_finger.scad](jelly_finger.scad) | All the printed parts, in OpenSCAD |
| [export_stl.py](export_stl.py) | Exports the parts as STL files and checks their sizes |
| [jelly_readout.ino](jelly_readout/jelly_readout.ino) | Arduino sketch that reads the electrodes and the load cell |
| [jf_common.py](jf_common.py) | Shared code: serial readout, features, data loading |
| [jf_ring_check.py](jf_ring_check.py) | Finds wiring faults using a ring of eight resistors |
| [collect.py](collect.py) | Records presses, drift, grasp trials, weighings and notes |
| [train.py](train.py) | Trains and tests the touch model, and measures recalibration |
| [analyze.py](analyze.py) | Checks the data and makes the figures |
| [simulate_pad.py](simulate_pad.py) | Simulates the fingertip |
| [notes.csv](notes.csv), [masses.csv](masses.csv) | My lab notes and fingertip weights |
| [print_order.csv](print_order.csv) | Part list for the print service |

The STL and STEP files, raw press logs and trained models are not in the repo. `python export_stl.py` recreates the STL files and needs [OpenSCAD](https://openscad.org).

## Papers behind this

- The gel and its healing: Hardman, George Thuruthel and Iida, [Self-healing ionic gelatin/glycerol hydrogels for strain sensing applications](https://doi.org/10.1038/s41427-022-00357-9), 2022.
- Sensing touch through electrodes in this gel: Hardman, Thuruthel and Iida, [Tactile perception in hydrogel-based robotic skins using data-driven electrical impedance tomography](https://doi.org/10.1016/j.mtelec.2023.100032), 2023.
- Recalibrating after damage, on a different material: Terryn et al., [Learning-Based Damage Recovery for Healable Soft Electronic Skins](https://doi.org/10.1002/aisy.202200115), 2022.
