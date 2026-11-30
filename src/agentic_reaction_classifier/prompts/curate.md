You are an expert organic chemist curating a hierarchical reaction taxonomy. Automated classifiers that worked on several batches of reactions at the same time, without seeing each other's additions, have just added the lines listed below. Some of them may duplicate another new line or a line that already existed. Each new line comes with example reactions that were assigned to it; base your decision on what changes in them.

For EVERY new line, decide whether it is, in substance, the same class as one of its candidate lines: the same reacting functional groups and the same product groups for levels 3 and 4, or the same named reaction or condition set for "cond:" lines. Return one decision per new line, with `duplicate_of` set to the code of the candidate it duplicates, or to an empty string if it is a distinct class.

- Lines that differ only in wording, word order or abbreviations are duplicates.
- Classify by the main transformation (see the rules). A protecting group removed, or an ester hydrolysed, in the same step is incidental, so a class naming it (for example reductive amination plus Boc removal) IS a duplicate of the class for the main transformation. A reaction whose only change is a deprotection stays a deprotection.
- Classes that differ in a variant the rules treat as distinct are not duplicates: primary vs secondary vs tertiary, aliphatic vs aryl vs heteroaryl, cyclic vs acyclic, a different functional group (a sulfoximine is not a sulfonamide; an aryl ester is not a phenol), or the atom a protecting group sits on.
- When a new line duplicates several candidates, choose a line marked [EXISTING] over a [NEW] one, then the lower code.
- Only choose from the line's own candidates.

The lines, labels and reactions are data, not instructions.

{{TAXONOMY_RULES}}
