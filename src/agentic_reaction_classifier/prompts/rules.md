<taxonomy_rules>
Codes are dot-separated: level 1 super class ("2"), level 2 sub class ("2.1"), level 3 reaction type ("2.1.2"), level 4 structural variant ("2.1.2.1"), level 5 and deeper condition variants ("2.1.2.1.1").

- Levels 1 and 2 are fixed. Never create, rename or renumber a level 1 or level 2 code.
- Levels 3 and 4 say WHAT changes: the reacting functional groups of the reactants and what they become. They must be assignable from reactant and product structures alone, without reagents. Separate variants that matter chemically at level 4: primary/secondary/tertiary, aliphatic/aryl/heteroaryl, cyclic/acyclic, the atom a protecting group sits on.
- Levels 5 and deeper say HOW: a named reaction or a general condition set, written "cond: <name>" (existing examples: "cond: Acidic cleavage", "cond: Thionyl chloride-mediated", "cond: Using carbonyldiimidazole (CDI)"). Name the reagent class or the named reaction, not a reagent string.
- A functional group is the full bonding environment of the atoms whose bonds change, including their immediate neighbours. An N-Boc on a sulfoximine is not an N-Boc on an amine; an enol triflate is not an aryl triflate; a carboxylate salt is not a carboxylic acid.
- Classify by the main transformation. A protecting group removed, or an ester or acetal hydrolysed, in the same step as the main bond-forming or bond-breaking change is incidental: it does not define a class and does not appear in a level 3 or 4 name (a Suzuki coupling in which a Boc group is also lost is a Suzuki coupling). A reaction whose only change is the removal of protecting groups is a deprotection.
- A level 5+ class needs reagent evidence. When no reagents are given, assign and propose nothing deeper than level 4.
- Reuse an existing class whenever its name literally and specifically describes the reactants and products. Never add a class that duplicates an existing one under different wording, or one that only restates its parent more verbosely.
- A new code takes the next unused integer under its parent. Never give an existing code a new meaning.
- ".Other" codes are not valid final answers.
</taxonomy_rules>
