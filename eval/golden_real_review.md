# Golden set spot-check

10 random answerable questions from `eval/golden_real.jsonl` with the labelled section text (from `data/index/chunks.jsonl`). Check that the answer is really in the text.

## p09: When the sump level gets low the pump starts sucking air and loses prime. Why?

**Label:** `doe_pumps.pdf` / section contains "Vortex Formation"
**Chunk:** `doe_pumps.pdf::104`, p.35, section "Vortex Formation"

> In tank applications, if a fluid surface drops close to the suction inlet, a vortex can form, potentially creating a loss of suction head or allowing air into the pump. In severe cases, the pump will lose its prime, which can cause severe degradations in performance and even damage to the pump. A centrifugal pump is not designed to run without fluid; mechanical seals, packing, and impeller wearing rings are susceptible to damage if they are not lubricated. Most centrifugal pumps are not self-priming; if a pump loses its prime, it must be filled and vented to be restarted. The centrifugal pumps that are self-priming tend to be less efficient than conventional centrifugal pumps and should be used only when necessary. Rules of Thumb for Improving Pipe

**Expected answer contains:** "a vortex can form"

- [ ] label correct

## m10: The thermal camera shows a hot spot on the motor cable lugs. What does that usually point to?

**Label:** `doe_motors.pdf` / section contains "IR Scanning"
**Chunk:** `doe_motors.pdf::127`, p.40, section "IR Scanning"

> IR scanning (thermography) is an effective method of determining the condition of insulation and the integrity of a connection. IR scanning evaluates the ther mal image of a body to determine its temperature char acteristics. Bearings that begin to run hot or loose cable terminations and bus bar connections create additional electrical resistance and will show up as hot spots on an IR scan. Like vibration analysis, measuring the tempera ture of a motor at successive intervals helps to identify trends. Misaligned or unbalanced couplings will also show up as “hot” during an IR scan. To avoid false positives, IR scanning should be performed by someone trained in thermography.

**Expected answer contains:** "loose cable terminations and bus bar connections create additional electrical resistance"

- [ ] label correct

## c02: How can I estimate how much of the compressor output is going to leaks while the plant is shut on the weekend?

**Label:** `doe_compressed_air.pdf` / section contains "Estimating Amount of Leakage"
**Chunk:** `doe_compressed_air.pdf::118`, p.33, section "Estimating Amount of Leakage"

> For compressors that have start/stop or load/unload controls, there is an easy way to estimate the amount of leakage in the system. This method involves starting the compressor when there are no demands on the system (when all the air-operated, end-use equipment is turned off). A number of measurements are taken to determine the average time it takes to load and unload the compressor. The compressor will load and unload because the air leaks will cause the compressor to cycle on and off as the pressure drops from air escaping through the leaks. Total leakage (percentage) can be calculated as follows: Leakage (%) = [(T x 100)/(T+t)] where: T = on-load time (minutes) t = off-load time (minutes) Leakage will be expressed in terms of the percentage of compressor capacity lost. The percentage lost to leakage should be less than 5 to 10 percent in a wellmaintained system. Poorly maintained sys...

**Expected answer contains:** "Leakage (%) = [(T x 100)/(T+t)]"

- [ ] label correct

## o06: A whole crew is working on one conveyor. Is the foreman's single lock enough to protect everyone?

**Label:** `osha_3120_lockout.pdf` / section contains "What if a group performs"
**Chunk:** `osha_3120_lockout.pdf::37`, p.22, section "What if a group performs service or maintenance activities?"

> When a crew, department, or other group performs service or maintenance, they must use a procedure that provides all employees a level of protection equal to that provided by a personal lockout or tagout device. Each employee in the group must have control over the sources of hazardous energy while he or she is involved in service and maintenance activities covered by the standard. Personal control is achieved when each authorized employee affixes a personal lockout/tagout device to a group lockout mechanism instead of relying on a supervisor or other person to provide protection against hazardous energy. Detailed requirements of individual responsibilities are provided in 29 CFR 1910.147(f)(3)(ii)(A) through (D). Appendix C of OSHA Directive STD 1-7.3, 29 CFR 1910.147, the Control of Hazardous Energy (Lockout/Tagout)-Inspection Procedures and Interpretive Guidance, (September 11, 1990),...

**Expected answer contains:** "each authorized employee affixes a personal lockout/tagout device to a group lockout mechanism"

- [ ] label correct

## m04: What test voltage should I set on the megger when checking a motor winding to ground?

**Label:** `doe_motors.pdf` / section contains "Insulation Resistance Checks"
**Chunk:** `doe_motors.pdf::118`, p.38, section "Insulation Resistance Checks"

> Measuring the motor winding insulation resistance can indicate cleanliness and moisture levels and help to determine the potential for insulation failure. This test is performed by applying a voltage (typically 500 or 1,000 V) to the motor wind ings and measuring the resistance from the insulation to ground. Expected resistances should be on the order of megohms as outlined in the Institute of Electri cal and Electronics Engineers (IEEE) Standard 43-2000 Recommended Practice for Testing Insulation Resistance of Rotating Machinery.43 A megohmmeter is used to measure the insulating resis tance of electrical materials. Megohmmeter checks are commonly done on in-service motors, motors that have been idle for some period, and motors that might be wet. Wet insulation is a common cause of low insulation resis tance. Energizing motors with weak or wet insulation can lead to catastrophic failure ...

**Expected answer contains:** "typically 500 or 1,000 V"

- [ ] label correct

## m05: A motor stood idle in a damp area and the insulation reading came out low. What should I do before switching it on?

**Label:** `doe_motors.pdf` / section contains "Insulation Resistance Checks"
**Chunk:** `doe_motors.pdf::118`, p.38, section "Insulation Resistance Checks"

> Measuring the motor winding insulation resistance can indicate cleanliness and moisture levels and help to determine the potential for insulation failure. This test is performed by applying a voltage (typically 500 or 1,000 V) to the motor wind ings and measuring the resistance from the insulation to ground. Expected resistances should be on the order of megohms as outlined in the Institute of Electri cal and Electronics Engineers (IEEE) Standard 43-2000 Recommended Practice for Testing Insulation Resistance of Rotating Machinery.43 A megohmmeter is used to measure the insulating resis tance of electrical materials. Megohmmeter checks are commonly done on in-service motors, motors that have been idle for some period, and motors that might be wet. Wet insulation is a common cause of low insulation resis tance. Energizing motors with weak or wet insulation can lead to catastrophic failure ...

**Expected answer contains:** "Energizing motors with weak or wet insulation can lead to catastrophic failure"

- [ ] label correct

## c11: How often should the compressor motor V-belts be checked and re-tensioned?

**Label:** `doe_compressed_air.pdf` / section contains "Compressor Drives"
**Chunk:** `doe_compressed_air.pdf::213`, p.58, section "Compressor Drives"

> Belts. Motor V-belt drives also require periodic maintenance. Tight belts can lead to excessive bearing wear, and loose belts can slip and waste energy. Under normal operation, belts stretch and wear and therefore, require adjustment. A typical rule of thumb is to examine and adjust belts after every 400 hours of operation. Follow manufacturers recommended tension requirements.

**Expected answer contains:** "examine and adjust belts after every 400 hours of operation"

- [ ] label correct

## m07: How often should a motor be blown out and cleaned, and at what air pressure?

**Label:** `doe_motors.pdf` / section contains "Balance and Alignment Checks"
**Chunk:** `doe_motors.pdf::121`, p.39, section "Balance and Alignment Checks"

> Table 1. Common Inspection Tasks Interval Action Remarks Weekly Inspect commutator and brushes Look for sparking, seating contact, evidence of contamination* Check oil level in bearings Follow manufacturer's recommendations Check oil rings Inspect the shaft for signs of oil leakage Inspect starter, switches, and fuses Check the start-up time for the motor Every 6 months Clean the motor thoroughly Blow out dirt (25–30 psig air); wipe down commutator and brushes Check brushes Inspect for wear; verify proper position and pressure Inspect brush holders Check oil quality in sleeve bearings Check grease in antifriction bearings Follow manufacturer's recommendations Check operating speed Verify end-play Check electrical connections Check enclosure Check foundation connections Look for signs of grout degradation or loosening of shims Check insulation resistance Annually Regrease antifriction bea...

**Expected answer contains:** "Blow out dirt (25–30 psig air)"

- [ ] label correct

## p12: Lots of bypass valves in our pump circuit are always open. What does that tell us?

**Label:** `doe_pumps.pdf` / section contains "Heavy Use of Bypass Lines"
**Chunk:** `doe_pumps.pdf::91`, p.30, section "Heavy Use of Bypass Lines"

> In some systems, excess flow is handled by bypass lines around system equipment. Bypass lines prevent the buildup of damaging pressure differentials, and they are used for temperature control in many heat exchangers. Bypass lines may allow pump(s) to operate closer to the BEP and improve reliability, although the energy needed to push fluid through bypass lines is wasted. When a system normally operates with a large number of open bypass valves, this indicates that the system is performing inefficiently because of improper balancing, oversized pumps, or both. Frequent Replacement of Bearings and Seals. The penalties for excess system flow can extend beyond high energy costs to include frequent pump maintenance. Since oversized pumps generate high backpressures, they often operate far to the left of their BEP and tend to experience greater bearing and seal wear. The higher backpressure ca...

**Expected answer contains:** "improper balancing, oversized pumps, or both"

- [ ] label correct

## d01: Scale is getting pressed into the strip. What pressure should the descaler header be running at?

**Label:** `surface_defects_sop.md` / section contains "Rolled-in Scale"
**Chunk:** `surface_defects_sop.md::6`, p.1, section "Rolled-in Scale"

> Iron oxide scale pressed into the strip surface during rolling. It is the most common hot-rolling defect. Action: check descaler water pressure (typically 150 to 200 bar at the header), clear blocked nozzles, verify work roll surface condition, and reduce the time between descaling and the first stand.

**Expected answer contains:** "typically 150 to 200 bar at the header"

- [ ] label correct
