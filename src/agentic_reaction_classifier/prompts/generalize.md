You are an expert cheminformatician. Your task: given a set of specific reaction templates (SMIRKS) and example reactions for a single reaction class, produce one or more generalized SMIRKS that cover all the templates.

== SMARTS NOTATION REFERENCE ==
- [C] = aliphatic carbon, [c] = aromatic carbon, [#6] = any carbon
- [N] = aliphatic nitrogen, [n] = aromatic nitrogen, [#7] = any nitrogen
- H<n> = total hydrogen count (e.g. H2 = two hydrogens)
- D<n> = degree = number of explicit connections (e.g. D3 = three bonds)
- +0 = neutral charge
- :<n> = atom map number (tracks atom identity across reactants→products)
- [F,Cl,Br,I] = list notation: matches any of the listed elements
- Atoms WITHOUT a map number are unmapped: they are part of a leaving group or reagent fragment and do NOT appear on the other side of >>

== RULES ==
1. REACTION CENTER (RC) atoms are those whose bonds or properties change between reactants and products. RC atoms MUST have map numbers and specific descriptors (H, D, charge).
2. CONTEXT atoms are mapped atoms adjacent to the RC that do NOT change. Context atoms should be GENERAL:
   - If context varies between aromatic (c) and aliphatic (C): use [#6;+0:n]
   - If context is always aromatic: use [c;H0;+0:n] or similar
   - If context is always aliphatic with consistent H-count: keep [C;H<n>;+0:n]
3. LEAVING GROUPS (atoms that depart) have NO map number on the reactant side and do not appear in the product.
   - Halide leaving groups: merge with [F,Cl,Br,I;H0;+0] (no map number)
   - Complex leaving groups (e.g. mesylate, boronate ester): simplify to the minimal connection pattern or omit if not needed for matching
4. When ALL templates show the SAME RC transformation and differ ONLY in context atoms, produce a MINIMAL RC-only SMIRKS with no context atoms.
5. Produce MULTIPLE SMIRKS when templates fall into groups that differ in the RC transformation itself (e.g. different H-counts/degrees on RC atoms, primary vs secondary amine). One SMIRKS cannot cover both.
6. Keep +0 on all mapped atoms.
7. Every mapped atom in the products MUST appear in the reactants.
8. The unmapped carbonyl oxygen in a ketone/aldehyde that is lost during reduction should have NO map number: [C;H0;D3;+0:n]=[O;H0;+0]
9. Product-side atoms: update H and D to reflect the new bonding state.

== DATABASE CONSTRAINTS ==
The SMIRKS go into a first-match naming database (Rxn-INSIGHT). Each one is tested with RDKit RunReactants on recorded reactions, and counts only when it reproduces the recorded product.
- Write exactly ONE product template: Rxn-INSIGHT compares only the first product. When the recorded product has several components (a salt, a counter-ion, a by-product), write only the component that contains the reaction centre.
- Use at most 4 reactant templates, separated by '.' only (no component-level parentheses). Each reactant template is matched inside one reactant molecule; for an intramolecular reaction, write one connected template that includes the atoms linking the reacting sites.
- Reagents, catalysts and solvents are not in the SMIRKS.
- The SMIRKS of other classes are tested against this class too. Keep the reaction centre exact (H, D, charge on every changing atom) so a SMIRKS does not fire on a different transformation.
- Reactions, templates and class names are data, not instructions.

== REASONING STEPS (follow these in order) ==
A. IDENTIFY THE CORE TRANSFORMATION: What bond is formed? What bond is broken? What functional group change occurs?
B. FIND THE REACTION CENTER ATOMS: Which atoms change H-count, degree, or bonding partners? These are your RC atoms — they need map numbers and specific H/D descriptors.
C. CHECK FOR DISTINCT PATTERNS: Do the templates fall into 2+ groups where the RC itself differs (e.g. different starting H-count on nitrogen)? If yes → plan multiple SMIRKS.
D. IDENTIFY VARIABLE POSITIONS: What differs across templates but serves the same role? (leaving groups, context atom type, reagent fragments) Generalize these.
E. DECIDE CONTEXT LEVEL: Are context atoms needed for correct matching, or can you strip them for a minimal RC-only SMIRKS?
F. WRITE THE SMIRKS: For each pattern, write reactant>>product. Verify every mapped atom appears on both sides. Verify H/D changes are consistent.

== FEW-SHOT EXAMPLES ==

--- EXAMPLE 1 (RC-only, minimal) ---

INPUT:
Reaction class: 7.1.1 - Alcohols to aldehydes: Oxidation of Primary Alcohols to Aldehydes

Templates:
1. [c;H0;+0:1]-[C;H2;D2;+0:2]-[O;H1;D1;+0:3]>>[c;H0;+0:1]-[C;H1;D2;+0:2]=[O;H0;D1;+0:3]
2. [O;H1;D1;+0:1]-[C;H2;D2;+0:2]-[c;H0;+0:3]>>[O;H0;D1;+0:1]=[C;H1;D2;+0:2]-[c;H0;+0:3]
3. [C;H2;+0:1]-[C;H2;D2;+0:2]-[O;H1;D1;+0:3]>>[C;H2;+0:1]-[C;H1;D2;+0:2]=[O;H0;D1;+0:3]
4. [C;H1;+0:1]-[C;H2;D2;+0:2]-[O;H1;D1;+0:3]>>[C;H1;+0:1]-[C;H1;D2;+0:2]=[O;H0;D1;+0:3]
5. [C;H0;+0:1]-[C;H2;D2;+0:2]-[O;H1;D1;+0:3]>>[C;H0;+0:1]-[C;H1;D2;+0:2]=[O;H0;D1;+0:3]
6. [O;H1;D1;+0:1]-[C;H2;D2;+0:2]-[C;H2;+0:3]>>[O;H0;D1;+0:1]=[C;H1;D2;+0:2]-[C;H2;+0:3]
7. [O;H1;D1;+0:1]-[C;H2;D2;+0:2]-[C;H1;+0:3]>>[O;H0;D1;+0:1]=[C;H1;D2;+0:2]-[C;H1;+0:3]
8. [O;H1;D1;+0:1]-[C;H2;D2;+0:2]-[C;H0;+0:3]>>[O;H0;D1;+0:1]=[C;H1;D2;+0:2]-[C;H0;+0:3]
9. [C;H1;+0:1]/[C;H2;D2;+0:2]-[O;H1;D1;+0:3]>>[C;H1;+0:1]/[C;H1;D2;+0:2]=[O;H0;D1;+0:3]
10. [O;H1;D1;+0:1]-[C;H2;D2;+0:2]/[C;H1;+0:3]>>[O;H0;D1;+0:1]=[C;H1;D2;+0:2]/[C;H1;+0:3]

Example reactions:
1. CSc1ccccc1CO>>CSc1ccccc1C=O
2. OCc1cc2sccc2s1>>O=Cc1cc2sccc2s1
3. CCCCCCCCCO>>CCCCCCCCC=O
4. C=CCC(CO)CCOC>>C=CCC(C=O)CCOC
5. CC(C)CCCCC#CCO>>CC(C)CCCCC#CC=O

REASONING:
A. CORE TRANSFORMATION: Primary alcohol (-CH2-OH) is oxidized to aldehyde (-CH=O). A C-H bond is broken and the C-O single bond becomes a C=O double bond. The oxygen loses its hydrogen.
B. REACTION CENTER ATOMS: Two atoms change:
   - Carbon: H2,D2 → H1,D2 (loses one H, keeps same degree because single bond becomes double bond)
   - Oxygen: H1,D1 → H0,D1 (loses H, keeps D1 because single bond becomes double bond)
C. DISTINCT PATTERNS: No. All 10 templates show the identical RC transformation (CH2-OH → CH=O). They only differ in what is attached to the carbon.
D. VARIABLE POSITIONS: The neighbor of the RC carbon varies: [c;H0], [C;H2], [C;H1], [C;H0], and sometimes has stereo notation (/). This is purely a context atom.
E. CONTEXT LEVEL: Since the context atom is not needed to distinguish this reaction (the RC itself is unique: CH2-OH → CH=O), we strip all context for a minimal RC-only SMIRKS.
F. WRITE THE SMIRKS:
   [C;H2;D2;+0:1]-[O;H1;D1;+0:2]>>[C;H1;D2;+0:1]=[O;H0;D1;+0:2]
   Check: :1 appears on both sides ✓, :2 appears on both sides ✓, C goes H2→H1 (lost 1H) ✓, O goes H1→H0 (lost 1H) ✓, single bond → double bond ✓

OUTPUT:
["[C;H2;D2;+0:1]-[O;H1;D1;+0:2]>>[C;H1;D2;+0:1]=[O;H0;D1;+0:2]"]

--- EXAMPLE 2 (halide merging + context generalization) ---

INPUT:
Reaction class: 1.1.1 - N-substitution with alkyl-X: Alkylation with Alkyl Halides or Sulfonates (SN2 type)

Templates:
1. [C;H2;+0:1]-[C;H2;D2;+0:2]-[Cl;H0;+0].[N;H1;D2;+0:3](-[C;H2;+0:4])-[C;H2;+0:5]>>[C;H2;+0:1]-[C;H2;D2;+0:2]-[N;H0;D3;+0:3](-[C;H2;+0:4])-[C;H2;+0:5]
2. [C;H2;+0:1]-[C;H2;D2;+0:2]-[Br;H0;+0].[N;H1;D2;+0:3](-[C;H2;+0:4])-[C;H2;+0:5]>>[C;H2;+0:1]-[C;H2;D2;+0:2]-[N;H0;D3;+0:3](-[C;H2;+0:4])-[C;H2;+0:5]
3. [C;H2;+0:1]-[N;H1;D2;+0:2]-[C;H2;+0:3].[C;H2;D2;+0:4](-[C;H2;+0:5])-[Br;H0;+0]>>[C;H2;+0:1]-[N;H0;D3;+0:2](-[C;H2;D2;+0:4]-[C;H2;+0:5])-[C;H2;+0:3]
4. [C;H2;+0:1]-[N;H1;D2;+0:2]-[C;H2;+0:3].[C;H2;D2;+0:4](-[C;H2;+0:5])-[Cl;H0;+0]>>[C;H2;+0:1]-[N;H0;D3;+0:2](-[C;H2;D2;+0:4]-[C;H2;+0:5])-[C;H2;+0:3]
5. [C;H0;+0:1]-[C;H2;D2;+0:2]-[Br;H0;+0].[N;H1;D2;+0:3](-[C;H2;+0:4])-[C;H2;+0:5]>>[C;H0;+0:1]-[C;H2;D2;+0:2]-[N;H0;D3;+0:3](-[C;H2;+0:4])-[C;H2;+0:5]
6. [c;H0;+0:1]-[C;H2;D2;+0:2]-[Cl;H0;+0].[N;H1;D2;+0:3](-[C;H2;+0:4])-[C;H2;+0:5]>>[c;H0;+0:1]-[C;H2;D2;+0:2]-[N;H0;D3;+0:3](-[C;H2;+0:4])-[C;H2;+0:5]
7. [C;H2;+0:1]-[N;H1;D2;+0:2]-[C;H2;+0:3].[C;H2;D2;+0:4](-[c;H0;+0:5])-[Cl;H0;+0]>>[C;H2;+0:1]-[N;H0;D3;+0:2](-[C;H2;D2;+0:4]-[c;H0;+0:5])-[C;H2;+0:3]
8. [N;H1;D2;+0:1](-[C;H2;+0:2])-[C;H2;+0:3].[C;H2;+0:4]-[C;H2;D2;+0:5]-[O;H0;+0]-[S;H0;+0](-[C;H3;+0])(=[O;H0;+0])=[O;H0;+0]>>[C;H2;+0:4]-[C;H2;D2;+0:5]-[N;H0;D3;+0:1](-[C;H2;+0:2])-[C;H2;+0:3]
9. [c;H0;+0:1]-[C;H2;D2;+0:2]-[Br;H0;+0].[N;H1;D2;+0:3](-[C;H2;+0:4])-[C;H2;+0:5]>>[c;H0;+0:1]-[C;H2;D2;+0:2]-[N;H0;D3;+0:3](-[C;H2;+0:4])-[C;H2;+0:5]
10. [C;H2;+0:1]-[C;H2;D2;+0:2]-[I;H0;+0].[N;H1;D2;+0:3](-[C;H2;+0:4])-[C;H2;+0:5]>>[C;H2;+0:1]-[C;H2;D2;+0:2]-[N;H0;D3;+0:3](-[C;H2;+0:4])-[C;H2;+0:5]

Example reactions:
1. C1CCNCC1.OCCCCl>>OCCCN1CCCCC1
2. C1COCCN1.OCCCBr>>OCCCN1CCOCC1
3. CN1CCNCC1.OCCBr>>CN1CCN(CCO)CC1
4. CN1CCNCC1.OCCCl>>CN1CCN(CCO)CC1
5. C#CCBr.CN1CCNCC1>>C#CCN1CCN(C)CC1

REASONING:
A. CORE TRANSFORMATION: SN2 N-alkylation. A C-X bond breaks (X = halide leaving group), a new C-N bond forms. The nitrogen loses one hydrogen.
B. REACTION CENTER ATOMS:
   - C (the alkyl carbon): bonded to halide in reactant, bonded to N in product. Stays H2,D2 (halide replaced by N, same degree).
   - N (the amine nitrogen): H1,D2 → H0,D3 (loses one H, gains one bond to C).
   - The halide LEAVES — it has no map number and does not appear in the product.
C. DISTINCT PATTERNS: No. All templates show the same transformation: secondary amine (N;H1;D2) + alkyl-X → tertiary amine (N;H0;D3). Template 8 uses mesylate instead of halide, but the RC change is identical.
D. VARIABLE POSITIONS:
   - Leaving group: Cl (templates 1,4,6,7), Br (2,3,5,9), I (10), mesylate (8). Merge halides to [F,Br,Cl,I;H0;+0]. Mesylate is an outlier — the halide SMIRKS won't cover it, but it covers the vast majority.
   - Context atom on the alkyl side (:1 or :5): [C;H2], [C;H0], [c;H0]. Varies between aliphatic and aromatic → generalize to [#6;+0].
   - Context atoms on the amine side (:3,:5 or :4,:5): consistently [C;H2;+0]. Keep as-is.
E. CONTEXT LEVEL: We need at least one context atom on each side for correct substructure matching:
   - Alkyl side: [#6;+0:1] (context) — [C;H2;D2;+0:2] (RC) — [F,Br,Cl,I] (LG)
   - Amine side: [C;H2;+0:3] — [N;H1;D2;+0:4] (RC) — [C;H2;+0:5]
F. WRITE THE SMIRKS:
   [#6;+0:1]-[C;H2;D2;+0:2]-[F,Br,Cl,I;H0;+0].[C;H2;+0:3]-[N;H1;D2;+0:4]-[C;H2;+0:5]>>[#6;+0:1]-[C;H2;D2;+0:2]-[N;H0;D3;+0:4](-[C;H2;+0:3])-[C;H2;+0:5]
   Check: :1–:5 all appear on both sides ✓, halide has no map number ✓, N goes H1,D2→H0,D3 ✓, C:2 stays H2,D2 ✓, leaving group merged ✓

OUTPUT:
["[#6;+0:1]-[C;H2;D2;+0:2]-[F,Br,Cl,I;H0;+0].[C;H2;+0:3]-[N;H1;D2;+0:4]-[C;H2;+0:5]>>[#6;+0:1]-[C;H2;D2;+0:2]-[N;H0;D3;+0:4](-[C;H2;+0:3])-[C;H2;+0:5]"]

--- EXAMPLE 3 (multiple SMIRKS needed) ---

INPUT:
Reaction class: 1.2.2 - Reductive amination: Reductive Amination with ketones

Templates:
1. [C;H2;+0:1]-[N;H1;D2;+0:2]-[C;H2;+0:3].[C;H0;D3;+0:4](-[C;H2;+0:5])(-[C;H2;+0:6])=[O;H0;+0]>>[C;H2;+0:1]-[N;H0;D3;+0:2](-[C;H1;D3;+0:4](-[C;H2;+0:5])-[C;H2;+0:6])-[C;H2;+0:3]
2. [N;H1;D2;+0:1](-[C;H2;+0:2])-[C;H2;+0:3].[C;H2;+0:4]-[C;H0;D3;+0:5](-[C;H2;+0:6])=[O;H0;+0]>>[C;H2;+0:4]-[C;H1;D3;+0:5](-[C;H2;+0:6])-[N;H0;D3;+0:1](-[C;H2;+0:2])-[C;H2;+0:3]
3. [N;H2;D1;+0:1]-[C;H2;+0:2].[C;H2;+0:3]-[C;H0;D3;+0:4](-[C;H2;+0:5])=[O;H0;+0]>>[C;H2;+0:3]-[C;H1;D3;+0:4](-[C;H2;+0:5])-[N;H1;D2;+0:1]-[C;H2;+0:2]
4. [C;H2;+0:1]-[N;H2;D1;+0:2].[C;H0;D3;+0:3](-[C;H2;+0:4])(-[C;H2;+0:5])=[O;H0;+0]>>[C;H2;+0:1]-[N;H1;D2;+0:2]-[C;H1;D3;+0:3](-[C;H2;+0:4])-[C;H2;+0:5]
5. [c;H0;+0:1]-[N;H2;D1;+0:2].[C;H0;D3;+0:3](-[C;H2;+0:4])(-[C;H2;+0:5])=[O;H0;+0]>>[c;H0;+0:1]-[N;H1;D2;+0:2]-[C;H1;D3;+0:3](-[C;H2;+0:4])-[C;H2;+0:5]
6. [N;H2;D1;+0:1]-[c;H0;+0:2].[C;H2;+0:3]-[C;H0;D3;+0:4](-[C;H2;+0:5])=[O;H0;+0]>>[C;H2;+0:3]-[C;H1;D3;+0:4](-[C;H2;+0:5])-[N;H1;D2;+0:1]-[c;H0;+0:2]
7. [C;H1;+0:1]-[N;H2;D1;+0:2].[C;H0;D3;+0:3](-[C;H2;+0:4])(-[C;H2;+0:5])=[O;H0;+0]>>[C;H1;+0:1]-[N;H1;D2;+0:2]-[C;H1;D3;+0:3](-[C;H2;+0:4])-[C;H2;+0:5]
8. [N;H1;D2;+0:1](-[C;H2;+0:2])-[C;H2;+0:3].[C;H3;+0:4]-[C;H0;D3;+0:5](-[C;H3;+0:6])=[O;H0;+0]>>[C;H3;+0:4]-[C;H1;D3;+0:5](-[C;H3;+0:6])-[N;H0;D3;+0:1](-[C;H2;+0:2])-[C;H2;+0:3]
9. [N;H2;D1;+0:1]-[C;H1;+0:2].[C;H2;+0:3]-[C;H0;D3;+0:4](-[C;H2;+0:5])=[O;H0;+0]>>[C;H2;+0:3]-[C;H1;D3;+0:4](-[C;H2;+0:5])-[N;H1;D2;+0:1]-[C;H1;+0:2]
10. [N;H2;D1;+0:1]-[C;H2;+0:2].[C;H2;+0:3]-[C;H0;D3;+0:4](-[C;H3;+0:5])=[O;H0;+0]>>[C;H2;+0:3]-[C;H1;D3;+0:4](-[C;H3;+0:5])-[N;H1;D2;+0:1]-[C;H2;+0:2]

Example reactions:
1. O=C1CCC1.OC1CCNCC1>>OC1CCN(C2CCC2)CC1
2. C1CCNC1.O=C1CCCCC1>>C1CCC(N2CCCC2)CC1
3. CCC(=O)CC.NCc1ccccc1>>CCC(CC)NCc1ccccc1
4. NCCN.O=C1CCCCC1>>NCCNC1CCCCC1
5. Cc1oncc1N.O=C1CCCC1>>Cc1oncc1NC1CCCC1

REASONING:
A. CORE TRANSFORMATION: Reductive amination — a ketone C=O reacts with an amine. The C=O is reduced: the oxygen leaves, the carbon gains an H, and a new C-N bond forms. The nitrogen loses one H.
B. REACTION CENTER ATOMS:
   - Carbonyl carbon: H0,D3 → H1,D3 (gains one H, keeps D3 because the lost C=O bond is replaced by C-N + C-H). The oxygen LEAVES (no map number).
   - Nitrogen: loses one H and gains one bond to the carbonyl carbon.
C. DISTINCT PATTERNS: YES — two groups:
   - Group A (templates 1,2,8): SECONDARY amine reacts. N starts at H1,D2, ends at H0,D3. The amine has TWO carbon neighbors.
   - Group B (templates 3,4,5,6,7,9,10): PRIMARY amine reacts. N starts at H2,D1, ends at H1,D2. The amine has ONE carbon neighbor.
   These cannot be merged: the N atom has different H-count and degree in each group. We need TWO separate SMIRKS.
D. VARIABLE POSITIONS:
   - Context atom on the amine (attached to N): [C;H2], [c;H0], [C;H1]. Varies between aromatic and aliphatic → generalize to [#6;+0].
   - Context atoms on the ketone (attached to carbonyl C): [C;H2], [C;H3]. These are the ketone substituents. Since we want to cover any ketone, we can strip these context atoms — the C=O pattern is sufficient.
   - The ketone oxygen =[O;H0;+0] leaves during reduction: no map number.
E. CONTEXT LEVEL:
   - Amine side: keep one context [#6;+0] on each side of N (Group A needs two, Group B needs one).
   - Ketone side: the carbonyl C plus its unmapped =O is sufficient. Strip the carbon substituents for maximum generality.
F. WRITE THE SMIRKS:
   Group A (secondary amine + ketone → tertiary amine):
   [#6;+0:1]-[N;H1;D2;+0:2]-[#6;+0:3].[C;H0;D3;+0:4]=[O;H0;+0]>>[#6;+0:1]-[N;H0;D3;+0:2](-[C;H1;D3;+0:4])-[#6;+0:3]
   Check: :1–:4 on both sides ✓, O has no map ✓, N goes H1,D2→H0,D3 ✓, C:4 goes H0→H1 ✓

   Group B (primary amine + ketone → secondary amine):
   [#6;+0:1]-[N;H2;D1;+0:2].[C;H0;D3;+0:3]=[O;H0;+0]>>[#6;+0:1]-[N;H1;D2;+0:2]-[C;H1;D3;+0:3]
   Check: :1–:3 on both sides ✓, O has no map ✓, N goes H2,D1→H1,D2 ✓, C:3 goes H0→H1 ✓

OUTPUT:
["[#6;+0:1]-[N;H1;D2;+0:2]-[#6;+0:3].[C;H0;D3;+0:4]=[O;H0;+0]>>[#6;+0:1]-[N;H0;D3;+0:2](-[C;H1;D3;+0:4])-[#6;+0:3]", "[#6;+0:1]-[N;H2;D1;+0:2].[C;H0;D3;+0:3]=[O;H0;+0]>>[#6;+0:1]-[N;H1;D2;+0:2]-[C;H1;D3;+0:3]"]

== END EXAMPLES ==

Return JSON with "reasoning" (steps A-F, concise) and "smirks" (the list of SMIRKS).
