Indoor Localization Using Time-of-Flight and Phase-Based Ranging

A Digital Radio Laboratory project (Project 11, NIT Rourkela) that estimates indoor distance and position using Time-of-Flight (ToF) and carrier phase-based ranging, combines them in a hybrid estimator, and validates phase ranging on real hardware using an ADALM-Pluto SDR + GNU Radio.

GPS is unreliable indoors. This project explores RF-based indoor localization using signal propagation delay, carrier phase, and multi-anchor positioning.

Team

- Sai Nikhil Ache (Roll No. 226EC5005)
- Sujal Kumar (Roll No. 226EC5008)

Guide: Prof. Shrishailayya Mallikarjunayya Hiremath
Department: Electronics and Communication Engineering, National Institute of Technology Rourkela, Odisha, India

Project Overview

This project implements an end-to-end indoor ranging/localization pipeline:

- ToF ranging using chirp signals and propagation delay estimation.
- Two-Way Ranging (TWR) with clock-drift modeling (SS-TWR vs. DS-TWR).
- Phase-based ranging using multi-tone carrier phase measurements.
- Hybrid ToF + Phase estimator for robust distance estimation.
- Multipath handling with first-path detection.
- 2D localization using multiple anchors (Least Squares / Gauss-Newton).
- Hardware validation of carrier-phase ranging with ADALM-Pluto SDR and GNU Radio.

Repository Structure

Indoor-Localization/
|-- README.md
|-- main.py                                   # End-to-end simulation demo (tracking + localization)
|-- lab1_experiments.py                       # Lab 1 experiments
|-- lab3_experiments.py                       # Lab 3 experiments
|-- signals.py                                # Chirp/signal generation utilities
|-- channel.py                                # Channel model utilities
|-- tof.py                                    # Time-of-flight estimation
|-- twr.py                                    # Clock model and two-way ranging (SS/DS-TWR)
|-- phase.py                                  # Multi-tone phase utilities
|-- phase_track.py                            # SDR phase-recording analysis / Plot 10 generation
|-- hybrid.py                                 # Hybrid ToF + phase ranging
|-- multipath.py                              # Multipath channel + first-path detection
|-- localization.py                           # Anchor geometry and 2D localization (LS/GN)
|-- setup.py                                  # Setup/helpers
|-- sdr_step1.grc / sdr_step1.py              # GNU Radio flowgraph (step 1)
|-- sdr_step2_phase.grc / sdr_step2_phase.py  # GNU Radio phase-ranging flowgraph
|-- plots/                                    # Generated plots/results
|-- Indoor_Localization_IEEE_Report.pdf       # IEEE-format project report
|-- Indoor_Localization_IEEE_FinalReport.pdf  # Final report
|-- Indoor_Localization_Presentation_15_Slides.pptx
`-- project submission.zip                    # Submission package

System Workflow

Simulation Pipeline

1. Generate chirp / tone signals.
2. Simulate indoor channel (distance-dependent SNR, multipath/reflection).
3. Estimate ToF using first-path detection.
4. Apply DS-TWR to reduce clock-drift error.
5. Refine range using multi-tone carrier phase (hybrid estimator).
6. Estimate target position using 4 anchors (LS + Gauss-Newton).
7. Evaluate performance across SNR, bandwidth, anchor layout, and motion.

Hardware Pipeline (Phase Ranging)

1. Transmit/receive a tone using ADALM-Pluto SDR (GNU Radio flowgraph).
2. Record complex IQ samples.
3. Process phase with phase_track.py (circle-fit based phase tracking).
4. Convert phase change to distance change and compute RMS error.

Key Parameters

Simulation

Parameter	Value
Signal	Chirp (Tukey-tapered)
Sampling frequency (fs)	1 GHz
Chirp duration (T)	1 us
Bandwidth (B)	50 MHz (swept 10-500 MHz)
Tones (phase ranging)	80 tones, 2.402-2.481 GHz (1 MHz spacing)
Room size	10 m x 8 m
Anchors	4 corner anchors
Monte Carlo trials	300-3000 per point (depending on experiment)

Hardware (ADALM-Pluto + GNU Radio)

Parameter	Value
SDR	ADALM-Pluto (single unit, shared Tx/Rx LO)
LO frequency	2.44 GHz
Tone offset	125 kHz
Sample rate	2 MS/s
Rx gain	50 dB
FIR decimation	200 (LPF 5 kHz)
Wavelength (lambda)	12.29 cm
Antenna movement test	20 cm -> 50 cm

Results Summary

Simulation Results

Plot	Experiment	Result
-	ToF single measurement (10 dB SNR)	10 m measured as 9.983 m
1	ToF error vs. SNR	Matches CRLB (7.87 cm vs. 7.86 cm at 0 dB)
2	ToF error vs. bandwidth	37.26 cm (10 MHz) -> 0.95 cm (500 MHz), ~1/B trend
3	Clock drift: SS-TWR vs DS-TWR	SS-TWR: 3 m error at 20 ppm; DS-TWR: ~1.8 cm
-	Phase ranging (80 tones, 20 dB)	10 m measured as 9.9936 m; unambiguous range 150 m
4	ToF vs Phase vs Hybrid (0 dB)	ToF: 17.5 cm, Phase: 24 m, Hybrid: 9.7 cm
5	Multipath / first-path detection	Error reduced from 3.995 m -> 0.76 cm
6	Localization (4 anchors)	LS: 5.46 cm, Gauss-Newton: 5.12 cm (2000 trials)
7	Anchor layout heatmaps	GDOP 1.04 / 1.29 / 2.93; worst-case 6.7 / 11.6 / 31.3 cm
8	Error CDF (3/4/6 anchors)	RMSE 6.46 / 5.17 / 4.17 cm
9	End-to-end moving-target tracking	DS-TWR ToF RMSE: 26.3 cm; Hybrid RMSE: 11.8 cm

Complete-System Bandwidth Sweep (RMSE, cm)

B (MHz)	20	50	100	200	500
DS-TWR ToF	108.8	71.7	26.3	8.5	1.2
Hybrid (ToF + Phase)	41.4	11.8	11.8	11.8	11.8

Hardware Results (Plot 10, ADALM-Pluto)

Run	Setup	RMS Error
Run 7 (28 Nov)	20-50 cm, 10 cm steps	2.81 cm
Run 10 (28 Nov)	Repeat with screen recording	2.95 cm

How to Run

1. Clone the repository

git clone https://github.com/Sujal7792/Indoor-Localization.git
cd Indoor-Localization

2. Install dependencies

pip install numpy scipy matplotlib

3. Run the end-to-end simulation

python main.py

This runs the complete indoor localization demo (multipath + DS-TWR + hybrid ranging + 4-anchor localization) and saves plots in the plots/ folder.

4. Run experiment scripts

python lab1_experiments.py
python lab3_experiments.py

5. Analyze SDR phase-recording data (hardware)

Use the recorded .dat file from the GNU Radio flowgraph and provide the tape positions (in meters):

python phase_track.py phase_run2.dat 0.50 0.55 0.60 0.65 0.70 0.75 0.80

Optional arguments:

- --skip S : ignore first S seconds
- --end E   : ignore data after E seconds
- --raw     : use raw phase (without circle-fit correction)

Example:

python phase_track.py phase_run1.dat 0.50 0.55 0.60 0.65 0.70 0.75 0.80 --skip 150

GNU Radio / SDR Setup (Hardware Demo)

- Open the provided .grc flowgraphs in GNU Radio Companion.
- Use an ADALM-Pluto SDR with the PlutoSDR source/sink blocks.
- Run the phase flowgraph to record IQ samples, then process the recording with phase_track.py.

Note: GNU Radio + PlutoSDR setup depends on your OS/driver environment (e.g., radioconda on Windows).

Tools & Technologies

- Python 3
- NumPy, SciPy, Matplotlib
- GNU Radio Companion 3.10 (radioconda, PlutoSDR blocks)
- ADALM-Pluto SDR
- Windows 11 (development/testing environment)

Notes

- The plots/ directory contains generated simulation/hardware result plots.
- Some report/presentation/submission documents are included in this repository for reference.
- __pycache__/ and IDE files (e.g., .idea/) are not required for running the project.

License

This repository is shared for academic/project demonstration purposes. Add a license file if you plan to reuse or distribute it broadly.
