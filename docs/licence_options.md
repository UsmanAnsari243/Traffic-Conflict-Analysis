# Licence options (draft for the owner to decide)

Status: draft only. No LICENSE file has been added, and none will be until the owner chooses (finding N-H-22). Today the repository has no licence, which means nobody except the owner has permission to use, copy or change it. This note is not legal advice.

## What the project depends on

Read from the installed package metadata on 2026-12-15 (Python 3.11.9 environment built from the project lock):

| Package | Licence (as the package states it) | Why it matters |
|---|---|---|
| ultralytics (YOLO detector and trainer) | AGPL-3.0 | Strong copyleft. If the Studio is offered to others over a network, AGPL asks you to offer them the source of the whole combined program under AGPL too |
| torch | Apache-2.0 and BSD-style | Permissive |
| numpy, pandas, scikit-learn, joblib | BSD-3-Clause (numpy lists several permissive parts) | Permissive |
| scipy | BSD | Permissive |
| shap | MIT | Permissive |
| pyarrow | Apache-2.0 | Permissive |
| eclipse-sumo (traffic simulator, used as an external tool) | EPL-2.0 or GPL-2.0-or-later | Runs as a separate program; this project only calls it |

OpenCV (headless build) was not installed in the environment used for this note, so its licence is not stated here; check it before choosing.

## Options

1. **AGPL-3.0 for the whole project.** Matches the detector library, so there is no conflict. Anyone who runs a modified Studio as a service must share their source. Good if the aim is to keep derived work open; awkward for companies that would like to build on it.
2. **MIT or Apache-2.0 for the project code, with the detector kept separate.** Needs the project to avoid shipping or linking ultralytics in a way that makes the combined work AGPL, for example by letting users install it themselves or by swapping in a detector with a permissive licence. That is a design change, not just a file. Apache-2.0 adds an explicit patent grant; MIT is shorter.
3. **A permissive licence anyway, and accept the mismatch.** Not recommended without legal advice: the combined program would still carry AGPL duties through ultralytics, and the licence file would suggest otherwise.
4. **No public licence yet (all rights reserved), shared by agreement.** Safe for a university project that is not released; it blocks outside reuse and any open-source claim.
5. **Dual licensing.** Possible only if the owner holds all the rights in the code, including contributions from teammates, and the detector is handled as in option 2.

## Things to settle first

- Who holds the rights in the code (the owner alone, teammates, the university)? Check any course or supervisor rules.
- Whether the datasets and videos used may be redistributed (see DATA-3, still open).
- Whether the project will be run by others as a network service (AGPL matters most then).

## Where the choice shows up

The README, the package metadata, the Docker image labels and the model card text currently state no licence. Once chosen, those four places should be updated together with the LICENSE file.
