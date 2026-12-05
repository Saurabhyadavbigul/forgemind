# Held-out set: label review

Source: `eval/my_questions.txt` (25 questions in Hinglish plant-floor language, written without access to the indexed text).
Question wording is unchanged; only the trailing `[TRAP]` marker was removed. Labels were found by searching `data/index/chunks.jsonl`;
every label was checked with `python scripts/check_golden.py eval/golden_heldout.jsonl` (0 problems).

For each answerable question: the gold section(s) and 300 characters of the chunk that holds the evidence. Please mark each one.

## h01  answerable

> ID fan ki motor 4-5 amp zyada kheench rahi hai nameplate se, body pe haath nahi rakh pa rahe. kya dekhu pehle

Gold: `doe_motors.pdf` / *Horsepower*; `doe_motors.pdf` / *Common Motor Selection Problems*; `doe_motors.pdf` / *Overvoltage and Undervoltage*

**PARTIAL: manuals explain overload heating, service factor and low-voltage current draw, but give no step-by-step check list for an over-current motor**

Gold chunk `doe_motors.pdf::132` (p41, section *Horsepower*):

> ... recommended. In general, the service factor rating applies to short-term or occasional overloads. Operating a motor above its rated horsepower can shorten the life of its insulation. As a guideline, motor life is reduced by one-half if the motor is operated continuously at the service factor level....

- [ ] Human: agree / disagree

## h02  answerable

> motor teesri baar jal gayi, sahab bol rahe rewind karwa lo, naya lena better hai ya rewind?

Gold: `doe_motors.pdf` / *Establishing a Motor Management Program*; `doe_pumps.pdf` / *Replace Motors*

Gold chunk `doe_motors.pdf::102` (p34, section *Efficiency Opportunity No. 2: Establishing a Motor Management Program*):

> ...rs, correct system issues, and consider enclosure upgrades. Chronic motor failures can occur because of misuse, misapplica tion, unsuitability for the operating environment, misalign ment/vibration, or poor maintenance practices. General guidelines on motor replacement and repair options can be foun...

- [ ] Human: agree / disagree

## h03  answerable

> 75 kw ki motor lagi hai par load mushkil se 30-35 kw ka hai. chalne do ya chhoti lagwayein?

Gold: `doe_motors.pdf` / *Common Motor Selection Problems*; `doe_motors.pdf` / *Load-Duty Cycle*

Gold chunk `doe_motors.pdf::85` (p28, section *Common Motor Selection Problems*):

> ...ficient when operat ing between 70% to 80% of rated output. A good rule of thumb is to size motors to operate at about 75% load. This will also provide a safety margin for occasional opera tional changes that require a higher load; problems such as voltage unbalance that require motor derating; and ...

- [ ] Human: agree / disagree

## h04  answerable

> cooling tower pump pe VFD lagwane ka plan hai, sach me bijli bachegi ya bas paisa lagega?

Gold: `doe_pumps.pdf` / *Use Variable Frequency Drives*; `doe_pumps.pdf` / *Controlling Pumps with Adjustable Speed Drives*

Gold chunk `doe_pumps.pdf::173` (p57, section *Controlling Pumps with Adjustable Speed Drives*):

> ...s. As a pump’s speed decreases, it generates less pressure. In high-static-head applications, the use of VFDs can slow a pump down so that it operates at or near shut-off head conditions. The pump thus experiences the same harsh conditions that the manufacturer attempts to guard against when setting...

- [ ] Human: agree / disagree

## h05  answerable

> PF 0.7 ke aas paas aa raha hai, bijli bill me penalty aa rahi. motor side se kya kar sakte hain

Gold: `doe_motors.pdf` / *Common Motor Selection Problems*; `doe_motors.pdf` / *Harmonics*

Gold chunk `doe_motors.pdf::87` (p28, section *Common Motor Selection Problems*):

> ... often face sub stantial power factor penalties; therefore, many facilities invest in capacitors to increase their overall power factor and thus minimize these costs. For additional informa tion, refer to the “Power Factor Correction” chapter of AMO’s Continuous Energy Improvement in Motor Driven Sy...

- [ ] Human: agree / disagree

## h06  answerable

> teeno phase me voltage barabar nahi aa raha, ek phase thoda kam hai. motor pe koi farak padega?

Gold: `doe_motors.pdf` / *Unbalances*

Gold chunk `doe_motors.pdf::185` (p52, section *Unbalances*):

> ... to motor damage or failure. Therefore, phase voltages in a plant should be monitored, and if the unbalance exceeds 1%, corrective action should be taken. Methods for correcting unbalanced voltages include redis tributing single-phase loads or having the utility correct the supply voltage unbalance....

- [ ] Human: agree / disagree

## h07  answerable

> flow kam karna tha to operator ne delivery valve aadha band kar diya. ye theek hai kya long term?

Gold: `doe_pumps.pdf` / *Highly Throttled Flow Control Valves*; `doe_pumps.pdf` / *Indications of Oversized Pumps*

Gold chunk `doe_pumps.pdf::89` (p29, section *Highly Throttled Flow Control Valves*):

> Throttle valves affect system flow in two principal ways: ■ Shifting system flow balance, forcing flow rates in different system branches to increase or decrease ■ Changing the overall system backpressure— essentially causing the pump to “see” a different system, which shifts its operating point alo...

- [ ] Human: agree / disagree

## h08  answerable

> pump se kankad jaisi khad khad awaaz aa rahi hai aur pressure gauge ki sui hil rahi hai

Gold: `doe_pumps.pdf` / *Cavitation*

**PARTIAL: manuals describe cavitation and its damage; the 'gravel noise' symptom itself is only in the synthetic maintenance logs**

Gold chunk `doe_pumps.pdf::73` (p24, section *Cavitation and Internal Recirculation*):

> Cavitation is a damaging condition that erodes pump impellers, shortening their operating lives and accelerating the wear rate of bearings and seals in the process. As illustrated in Figure 5, cavitation is both a problem itself and an indication of poor system performance. Cavitation occurs when th...

- [ ] Human: agree / disagree

## h09  answerable

> pump ki rpm thodi kam kar dein to power me kitna farak aayega roughly?

Gold: `doe_motors.pdf` / *Common Motor Selection Problems*; `doe_motors.pdf` / *Fluid Systems*; `doe_motors.pdf` / *Affinity Laws*

Gold chunk `doe_motors.pdf::88` (p29, section *Common Motor Selection Problems*):

> ...epower loading imposed on a motor by centrifu gal equipment varies as the third power or cube of its rotational speed. In contrast, the quantity of air or flow of water delivered varies linearly with speed. Premium efficiency motors tend to operate with reduced “slip” or at a slightly higher speed t...

- [ ] Human: agree / disagree

## h10  answerable

> pump ki bypass line saal bhar se khuli padi hai, isme kuch nuksaan hai kya?

Gold: `doe_pumps.pdf` / *Heavy Use of Bypass Lines*

Gold chunk `doe_pumps.pdf::91` (p30, section *Heavy Use of Bypass Lines*):

> ...operate closer to the BEP and improve reliability, although the energy needed to push fluid through bypass lines is wasted. When a system normally operates with a large number of open bypass valves, this indicates that the system is performing inefficiently because of improper balancing, oversized p...

- [ ] Human: agree / disagree

## h11  answerable

> lagta hai pump hi bada laga diya design walon ne, kaise confirm karein?

Gold: `doe_pumps.pdf` / *Indications of Oversized Pumps*; `doe_pumps.pdf` / *Match Pumps to System Requirements*

Gold chunk `doe_pumps.pdf::87` (p29, section *Indications of Oversized Pumps Related Tip Sheets*):

> ...ently relative to the needs of its system. Common Indications of Oversizing There are five common indications that a pump is oversized: excessive flow noise, highly throttled flow control valves, heavy use of bypass lines, frequent replacements of bearings and seals, and intermittent pump operation....

- [ ] Human: agree / disagree

## h12  answerable

> compressor full load pe hai fir bhi shop floor pe 5 bar bhi nahi mil raha

Gold: `doe_compressed_air.pdf` / *Fact Sheet 4: Pressure Drop*; `doe_compressed_air.pdf` / *What Causes Pressure Drop?*

**PARTIAL: manuals cover pressure drop between compressor and point of use (their index maps 'operator experiencing low pressure' here); leaks and capacity are other possible causes**

Gold chunk `doe_compressed_air.pdf::131` (p36, section *What Causes Pressure Drop?*):

> Any type of obstruction, restriction, or roughness in the system will cause resistance to air flow and cause pressure drop. In the distribution system, the highest pressure drops usually are found at the points- of-use, including undersized or leaking hoses, tubes, disconnects, filters, regulators a...

- [ ] Human: agree / disagree

## h13  answerable

> raat ko plant band rehta hai fir bhi compressor load unload karta rehta hai, kahan ja rahi hai hawa?

Gold: `doe_compressed_air.pdf` / *Estimating Amount of Leakage*; `doe_compressed_air.pdf` / *Fact Sheet 3: Compressed Air System Leaks*

Gold chunk `doe_compressed_air.pdf::118` (p33, section *Estimating Amount of Leakage*):

> ...e the amount of leakage in the system. This method involves starting the compressor when there are no demands on the system (when all the air-operated, end-use equipment is turned off). A number of measurements are taken to determine the average time it takes to load and unload the compressor. The c...

- [ ] Human: agree / disagree

## h14  answerable

> line me leakage bahut hai lagta hai, kaise dhoondhein aur kitna nuksaan hota hai paise me?

Gold: `doe_compressed_air.pdf` / *Leak Detection*; `doe_compressed_air.pdf` / *Fact Sheet 3: Compressed Air System Leaks*; `doe_compressed_air.pdf` / *Establishing a Leak Prevention Program*

**PARTIAL: detection methods and '20 to 30 percent of output wasted' are covered; no ready money-per-leak figure in the index**

Gold chunk `doe_compressed_air.pdf::122` (p34, section *Ultrasonic Leak Detection*):

> Ultrasonic leak detection is probably the most versatile form of leak detection. Because of its capabilities, it is readily adapted to a variety of leak detection situations. The principle behind ultrasonic leak detection is simple. In a pressure or vacuum leak, the leak flows from a high-pressure l...

- [ ] Human: agree / disagree

## h15  answerable

> log compressed air se kapde aur floor jhaad rahe hain, isko rokna zaruri hai kya?

Gold: `doe_compressed_air.pdf` / *Open Blowing*; `doe_compressed_air.pdf` / *Personnel Cooling*; `doe_compressed_air.pdf` / *Fact Sheet 2: Potentially Inappropriate Uses*

Gold chunk `doe_compressed_air.pdf::92` (p29, section *Open Blowing*):

> ...ean-up • Draining compressed air lines • Clearing jams on conveyors The alternatives to open blowing are vast. Some include: • Brushes • Brooms • Dust collection systems • Zero-air-loss auto drains • Blowers • Blowers with knives • Electric fans • Electric barrel pumps • Mixers • Engineered Nozzles....

- [ ] Human: agree / disagree

## h16  answerable

> pressure kam aa raha to compressor ka setting 7 se 8 bar kar dein? koi dikkat?

Gold: `doe_compressed_air.pdf` / *Fact Sheet 5: Compressed Air System Controls*; `doe_compressed_air.pdf` / *Fact Sheet 4: Pressure Drop*

**Units: manuals use psig; 7 to 8 bar is about 14.5 psi**

Gold chunk `doe_compressed_air.pdf::140` (p39, section *Fact Sheet 5: Compressed Air System Controls*):

> ...ents. A rule of thumb for systems in the 100 psig range is: for every 2 psi decrease in discharge pressure, energy consumption will decrease by approximately 1 percent at full output flow (check performance curves for centrifugal and two-stage, lubricant-injected, rotary screw compressors). There is...

- [ ] Human: agree / disagree

## h17  answerable

> receiver tank kyon lagate hain, chhota tank hone se kya problem aati hai?

Gold: `doe_compressed_air.pdf` / *Fact Sheet 6: Compressed Air Storage*; `doe_compressed_air.pdf` / *Air Receivers*

Gold chunk `doe_compressed_air.pdf::169` (p48, section *Fact Sheet 6: Compressed Air Storage*):

> The basic purpose of an air receiver is to store a volume of compressed air for use when needed. As shown in Fact Sheet 5, for load/ unload compressors, adequate storage acts to effectively increase efficiency. Storage can also be used to: • control demand events (peak demand periods) in a compresse...

- [ ] Human: agree / disagree

## h18  answerable

> shift change pe machine pe laga lock agle bande ko kaise handover karein?

Gold: `osha_3120_lockout.pdf` / *What if a shift changes*

Gold chunk `osha_3120_lockout.pdf::38` (p22, section *What if a shift changes during machine service or maintenance?*):

> ...ntinuity of lockout or tagout protection. This includes the orderly transfer of lockout or tagout device protection between outgoing and incoming shifts to control hazardous energy. When lockout or tagout devices remain on energy-isolation devices from a previous shift, the incoming shift members mu...

- [ ] Human: agree / disagree

## h19  answerable

> ek hi conveyor pe 4-5 fitter ek saath kaam kar rahe, sab apna apna lock lagayenge kya?

Gold: `osha_3120_lockout.pdf` / *What if a group performs*

Gold chunk `osha_3120_lockout.pdf::37` (p22, section *What if a group performs service or maintenance activities?*):

> ...al to that provided by a personal lockout or tagout device. Each employee in the group must have control over the sources of hazardous energy while he or she is involved in service and maintenance activities covered by the standard. Personal control is achieved when each authorized employee affixes ...

- [ ] Human: agree / disagree

## h20  answerable

> coil pe rolling direction me lambi seedhi lakeer aa rahi hai, kahan se ho sakti hai?

Gold: `surface_defects_sop.md` / *Scratches*

**NOTE: answer is in surface_defects_sop.md, a short SOP written for this demo (not a public manual)**

Gold chunk `surface_defects_sop.md::7` (p1, section *Scratches*):

> Long straight marks along the rolling direction caused by contact with guides, table rolls or the coiler. Action: inspect side guides and table rolls for seized rolls or sharp edges, and check pinch roll alignment. Trace the scratch position across the width to locate the source....

- [ ] Human: agree / disagree

## h21  TRAP (not answerable)

> bike ka engine garam ho raha hai aur coolant kam ho jata hai

Not in the manuals (motors, pumps, compressed air, lockout/tagout, steel surface defects). The system should abstain.

- [ ] Human: agree / disagree

## h22  TRAP (not answerable)

> ghar ka fridge ka compressor baar baar trip ho raha hai

Not in the manuals (motors, pumps, compressed air, lockout/tagout, steel surface defects). The system should abstain.

- [ ] Human: agree / disagree

## h23  TRAP (not answerable)

> car ke AC me gas kaise bharwate hain, kitna kharcha

Not in the manuals (motors, pumps, compressed air, lockout/tagout, steel surface defects). The system should abstain.

- [ ] Human: agree / disagree

## h24  TRAP (not answerable)

> laptop ka fan bahut shor kar raha hai, kya karu

Not in the manuals (motors, pumps, compressed air, lockout/tagout, steel surface defects). The system should abstain.

- [ ] Human: agree / disagree

## h25  TRAP (not answerable)

> DG set ki battery charge nahi ho rahi

Not in the manuals (motors, pumps, compressed air, lockout/tagout, steel surface defects). The system should abstain.

- [ ] Human: agree / disagree

## Summary

- Answerable: 20, traps: 5
- Only partly answerable from the manuals (kept as answerable, flagged above): h01, h08, h12, h14
- Fully unanswerable apart from the 5 traps: none
