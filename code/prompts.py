"""Frozen extraction prompts (prereg Appendix B). Frozen at git tag prereg-stage1; do not edit.

Each prompt takes the narrative through str.format(NARRATIVE=...) and must return JSON:
{"causes": int 0-3, "uncertainty": bool, "equipment_id": bool, "corrective_action": bool}
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "causes": {"type": "integer", "enum": [0, 1, 2, 3]},
        "uncertainty": {"type": "boolean"},
        "equipment_id": {"type": "boolean"},
        "corrective_action": {"type": "boolean"},
    },
    "required": ["causes", "uncertainty", "equipment_id", "corrective_action"],
    "additionalProperties": False,
}

_TAIL = ('Report: """{NARRATIVE}"""\n'
         'Return JSON only: {{"causes": int, "uncertainty": bool, "equipment_id": bool, '
         '"corrective_action": bool}}')

PRIMARY = (
    "You read one mine injury report written by a mine operator. Answer four questions about what the "
    "text says. Do not guess beyond the text.\n"
    "1. causes: how many distinct contributing causes does the text state? Answer 0, 1, 2 or 3 "
    "(3 means three or more).\n"
    "2. uncertainty: does the writer say explicitly that what happened, or why, is unclear, unknown or "
    "uncertain? true or false.\n"
    "3. equipment_id: does the text name a specific equipment identifier such as a unit number, model "
    'number or serial number? true or false. A generic name such as "loader" is false.\n'
    "4. corrective_action: does the text state an action taken or planned to prevent recurrence or to "
    "correct the hazard? Medical treatment of the injured person is false. true or false.\n" + _TAIL)

P1_REORDERED = (
    "You read one mine injury report written by a mine operator. Answer four questions about what the "
    "text says. Do not guess beyond the text.\n"
    "1. corrective_action: does the text state an action taken or planned to prevent recurrence or to "
    "correct the hazard? Medical treatment of the injured person is false. true or false.\n"
    "2. equipment_id: does the text name a specific equipment identifier such as a unit number, model "
    'number or serial number? true or false. A generic name such as "loader" is false.\n'
    "3. uncertainty: does the writer say explicitly that what happened, or why, is unclear, unknown or "
    "uncertain? true or false.\n"
    "4. causes: how many distinct contributing causes does the text state? Answer 0, 1, 2 or 3 "
    "(3 means three or more).\n" + _TAIL)

P2_PLAIN = (
    "Here is a short report about an accident at a mine. Read it and answer from the words in it only.\n"
    "- causes: count the separate reasons the report gives for why this happened (0, 1, 2, or 3 for "
    "three or more).\n"
    "- uncertainty: does the writer say they are not sure what happened or why? true or false.\n"
    "- equipment_id: is a particular machine named by a number, such as a unit, model or serial number? "
    "Just saying the kind of machine does not count. true or false.\n"
    "- corrective_action: does the report say something was fixed or will be done so it does not happen "
    "again? Treating the injured person does not count. true or false.\n" + _TAIL)

P3_ROLE = (
    "You are a mine safety analyst coding a report. Code only what is written.\n"
    "causes = number of distinct contributing causes stated (0, 1, 2, or 3 meaning three or more).\n"
    "uncertainty = true if the writer explicitly says what happened, or why, is unclear, unknown or "
    "uncertain; otherwise false.\n"
    "equipment_id = true if a specific equipment identifier (unit number, model number, serial number) "
    "is named; a generic equipment name is false.\n"
    "corrective_action = true if an action taken or planned to prevent recurrence or correct the hazard "
    "is stated; medical treatment of the injured person is false.\n" + _TAIL)

P4_EXCLUSIONS_FIRST = (
    "Two rules apply below. A generic equipment name such as \"loader\" or \"truck\" is not an equipment "
    "identifier. Medical treatment of the injured person is not a corrective action.\n"
    "Read the mine injury report and answer from the text only.\n"
    "1. causes: distinct contributing causes stated, 0, 1, 2 or 3 (three or more).\n"
    "2. uncertainty: the writer explicitly says what happened or why is unclear, unknown or uncertain "
    "(true/false).\n"
    "3. equipment_id: a specific unit, model or serial number is named (true/false).\n"
    "4. corrective_action: an action taken or planned to prevent recurrence or correct the hazard is "
    "stated (true/false).\n" + _TAIL)

P5_MINIMAL = (
    "causes: count of distinct contributing causes stated in the report (0-3, 3 = three or more). "
    "uncertainty: report explicitly says what happened or why is unclear/unknown/uncertain. "
    "equipment_id: specific unit, model or serial number named (generic names do not count). "
    "corrective_action: action to prevent recurrence or correct the hazard stated (medical treatment "
    "does not count). Use only the text.\n" + _TAIL)

PARAPHRASES = {"P1": P1_REORDERED, "P2": P2_PLAIN, "P3": P3_ROLE, "P4": P4_EXCLUSIONS_FIRST,
               "P5": P5_MINIMAL}
