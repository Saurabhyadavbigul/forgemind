# Electric Motor Maintenance Guide

> Sample document written for the ForgeMind demo. Replace with real manuals for production use.

## Overview

Three-phase induction motors drive most rotating equipment in a steel plant: conveyors, pumps, fans, roll stands and cranes. Most motor failures come from four causes: bearing failure, winding insulation breakdown from heat, contamination, and misalignment with the driven machine.

## Overheating

### Symptoms

The motor frame is too hot to touch, the thermal overload relay trips, there is a burning smell, or the winding temperature sensor (RTD or thermistor) raises an alarm. A rise of 10 °C above the rated winding temperature roughly halves insulation life.

### Common causes

- Blocked cooling: dust or scale packed on the fan cover and frame fins stops airflow.
- Overload: the driven load draws more than nameplate full-load current.
- Supply problems: voltage unbalance between phases above 1 percent, low voltage, or single-phasing after a blown fuse.
- Too many starts per hour, which heats the rotor and stator.
- Failing bearings that add friction.

### Corrective actions

1. Isolate and lock out the motor before any inspection.
2. Clean the fan cover, fan and cooling fins with dry compressed air.
3. Measure running current on all three phases with a clamp meter and compare with the nameplate full-load current.
4. Measure line voltages and calculate voltage unbalance; correct supply faults before restarting.
5. Check the number of starts per hour against the motor rating.
6. If the winding insulation resistance is below 1 megaohm plus 1 megaohm per kV of rated voltage, send the motor for rewinding or drying.

## Abnormal Vibration

### Symptoms

Higher vibration readings on the bearing housings, humming or rattling noise, loose foundation bolts.

### Common causes

Misalignment between the motor shaft and the driven shaft, unbalanced rotor or coupling, soft foot (one foot not sitting flat on the base), worn bearings, and bent shafts.

### Corrective actions

1. Check and retighten foundation bolts; correct soft foot with shims so that each foot moves less than 0.05 mm when its bolt is loosened.
2. Perform laser shaft alignment after any motor replacement.
3. Use vibration spectrum analysis: a peak at 1x running speed points to unbalance, a strong 2x peak with high axial vibration points to misalignment, and non-synchronous high-frequency peaks point to bearing defects.

## Bearing Lubrication

Grease bearings with the grease type and quantity on the motor lubrication plate. Over-greasing is as harmful as under-greasing: it raises bearing temperature and can push grease into the windings. Open the drain plug while greasing and run the motor for 10 to 20 minutes so excess grease can escape. Never mix greases with different thickeners.

## Insulation Resistance Testing

Test winding insulation with a megohmmeter at 500 V DC for motors up to 1 kV. Record the polarization index (the 10-minute reading divided by the 1-minute reading). A polarization index below 2 indicates moisture or contamination. Trend readings over time; a steady drop is more important than a single value.
