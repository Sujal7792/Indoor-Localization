=====================================================================
 INDOOR LOCALIZATION USING TIME-OF-FLIGHT AND PHASE-BASED RANGING
 Digital Radio Laboratory - Final Project Submission (Project 11)
=====================================================================

Students : Sai Nikhil Ache   (Roll No. 226EC5005)
           Sujal Kumar       (Roll No. 226EC5008)
Guide    : Shrishailayya Mallikarjunayya Hiremath
Dept. of Electronics and Communication Engineering
National Institute of Technology Rourkela, Odisha, India

---------------------------------------------------------------------
 PROJECT SUMMARY
---------------------------------------------------------------------
Location-aware IoT and 6G sensing need accurate positioning where GPS
fails. This project implements a ranging system that estimates
distance from signal propagation delay (time of flight, ToF) and from
carrier phase, combines them in a hybrid estimator, and locates a
target using several anchors. The effect of bandwidth, clock
synchronization and multipath on accuracy is studied in a complete
Python simulation, and carrier-phase ranging is validated on real
hardware with an ADALM-Pluto SDR and GNU Radio.

---------------------------------------------------------------------
 FOLDER CONTENTS
---------------------------------------------------------------------
01_Project_Video/
    01_Hardware_Demo_Antenna_Movement_and_Live_Phasor.mp4 (31 s)
        the antenna is moved on the table while GNU Radio shows the
        received spectrum and the phasor (dot) rotating
    02_Screen_Recording_GNU_Radio_Run_and_Result.mp4 (70 s)
        screen recording of the live GNU Radio run (spectrum, phasor,
        Tx attenuation / Rx gain sliders) and the Plot 10 result

02_PPT_Presentation/
    Indoor_Localization_Presentation_15_Slides.pptx  (15 slides:
        objectives, methodology, architecture, implementation,
        results, applications; speaker notes on every slide)

03_IEEE_Project_Report/
    Indoor_Localization_IEEE_Report.pdf  (IEEE format, 6 pages,
        no source code)

04_Source_Code/
    Simulation_Python/        Python simulation (Labs 1-3)
    Hardware_GNU_Radio_Pluto/ GNU Radio flowgraphs + phase_track.py
    HOW_TO_RUN.txt            Commands to run every file
    requirements.txt          Python packages

05_System_Architecture_and_Block_Diagrams/
    01 System architecture (simulation chain + hardware chain)
    02 GNU Radio flowgraph block diagram
    03 Localization setup (4 anchors, 10 m x 8 m room)
    04 Two-way ranging timing (SS-TWR and DS-TWR)
    05 Hybrid ToF + phase ranging
    06 Hardware phasor circle and leakage
    All_Block_Diagrams.pdf (all six in one file)

06_Simulation_Results/
    plot1 - plot9: simulation result plots exactly as saved by the
    Python scripts in the "plots" folder (see table below), plus
    plot_phase_ranging_80_tones.png (wrapped / unwrapped phase)

07_Hardware_Results/
    Plot 10 for run 7 (RMS 2.81 cm) and run 10 (RMS 2.95 cm),
    photo of the hardware setup

08_Output_Screenshots/
    Simulation/  screenshots of every lab step and its output
    Hardware/    Pluto kit, antenna setup, GNU Radio flowgraphs,
                 live spectrum and constellation, hardware results

---------------------------------------------------------------------
 KEY PARAMETERS
---------------------------------------------------------------------
Simulation : chirp, fs = 1 GHz, T = 1 us, B = 50 MHz (10-500 MHz
             swept), 10 % Tukey taper; 80 tones 2.402-2.481 GHz,
             1 MHz spacing; room 10 m x 8 m, 4 corner anchors;
             Monte Carlo 300-3000 trials per point.
Hardware   : ADALM-Pluto (one unit, Tx and Rx share one LO),
             LO 2.44 GHz, 125 kHz tone, 2 MS/s, cyclic buffer,
             Rx gain 50 dB, Freq Xlating FIR (LPF 5 kHz, decim. 200),
             lambda = 12.29 cm, antenna moved 20 -> 50 cm.

---------------------------------------------------------------------
 RESULTS SUMMARY
---------------------------------------------------------------------
Plot  What it shows                         Result
----  ------------------------------------  ---------------------------
 -    ToF single measurement (10 dB SNR)    10 m measured as 9.983 m
 1    ToF error vs SNR                      matches CRLB (7.87 vs
                                            7.86 cm at 0 dB)
 2    ToF error vs bandwidth                37.26 cm (10 MHz) to
                                            0.95 cm (500 MHz), ~1/B
 3    Clock drift, SS-TWR vs DS-TWR         SS-TWR 3 m at 20 ppm,
                                            DS-TWR about 1.8 cm
 -    Phase ranging, 80 tones (20 dB)       10 m measured as 9.9936 m,
                                            unambiguous range 150 m
 4    ToF vs phase vs hybrid (0 dB)         ToF 17.5 cm, phase 24 m,
                                            hybrid 9.7 cm
 5    Multipath, first-path detection       error 3.995 m -> 0.76 cm
 6    Localization, 4 anchors               LS 5.46 cm, Gauss-Newton
                                            5.12 cm (2000 trials)
 7    Anchor layout heat-maps               GDOP 1.04 / 1.29 / 2.93,
                                            worst 6.7 / 11.6 / 31.3 cm
 8    Error CDF, 3 / 4 / 6 anchors          RMSE 6.46 / 5.17 / 4.17 cm
 9    Complete system (multipath + noise    DS-TWR ToF 26.3 cm,
      + clock drift, moving target)         hybrid 11.8 cm
 10   Hardware phase ranging (Pluto)        run 7 RMS 2.81 cm,
                                            run 10 RMS 2.95 cm

Bandwidth sweep of the complete system (RMSE, cm):
    B (MHz)       20     50    100    200    500
    DS-TWR ToF  108.8   71.7   26.3    8.5    1.2
    Hybrid       41.4   11.8   11.8   11.8   11.8

Hardware runs:
    Run 7  (28 Nov): 20-50 cm, 10 cm steps, RMS 2.81 cm
    Run 10 (28 Nov): repeat with screen recording, RMS 2.95 cm
    Earlier runs (10 and 27 Nov) were used to fix leakage, overload
    and antenna placement .

---------------------------------------------------------------------
 TOOLS
---------------------------------------------------------------------
Python 3 (NumPy, SciPy, Matplotlib), GNU Radio Companion 3.10
(radioconda, PlutoSDR blocks), ADALM-Pluto SDR, Windows 11.
