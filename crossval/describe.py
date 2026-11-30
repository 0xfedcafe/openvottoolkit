"""Prints the names of the values that the analyses of a workspace produce, as JSON on its
last line: for every experiment, what Analysis.describe() gives for each analysis.

    python describe.py <workspace>

crossval.py runs it with the interpreter of every toolkit, so that values are compared by
their names and not by their place in a result, which differs between the toolkits.
"""
import json
import sys

from vot.workspace import Workspace

workspace = Workspace.load(sys.argv[1])
names = {}
for experiment in workspace.stack:
    names[experiment.identifier] = [[None if result is None else result.name for result in analysis.describe()]
                                    for analysis in experiment.analyses]
print(json.dumps(names))
