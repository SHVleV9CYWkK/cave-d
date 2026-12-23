# Maintenance plan

**Who.** The authors maintain the code repository and the dataset. Contact: contact@hueybai.com
and the GitHub issue tracker of the code repository.

**Where.** Code on GitHub (<https://github.com/SHVleV9CYWkK/cave-d>), data on Hugging Face Datasets
(<https://huggingface.co/datasets/Huey-Bai/cave-d>), and a Zenodo snapshot
of both with a DOI
(<https://doi.org/10.5281/zenodo.25407813>). This DOI covers all versions and resolves to the latest
one; each version also has its own DOI, listed on the Zenodo record. The Zenodo records are the
permanent copy: if the GitHub or Hugging Face copy moves, every version stays available there.

**Versions.** The paper's version is v1.2 (code tag `v1.2`, dataset revision `v1.2`, Zenodo version 1.2). It
adds the exploratory analyses X3 to X7 and the follow-up numbers; no result of an earlier version changed.
v1.0 (2026-12-20) and v1.1 (2026-12-22) stay available on Zenodo. The code tags `v1.1.1` and `v1.1.2` changed only
the figure script and the title in the documentation; they have no Zenodo record of their own. Later changes get a new version with a changelog entry on the Zenodo record;
earlier versions stay available. Every file in a version is listed in `SHA256SUMS`.

**What may change.** Corrections of errors in the data or code (with a changelog entry that says which
results, if any, they affect), new policies or judges added as new files, and removal of material on
request (see below). Published files of a version are never changed in place.

**Takedown.** Requests to remove data about a person, or other legal or ethical concerns, are handled
within 30 days; the files are removed from the current version and from the Hugging Face copy, and the
change is recorded.

**Compatibility.** Dependencies are pinned (Package.resolved, device/Package.resolved,
analysis/requirements.txt). The core and the simulator need only Swift 6.1 and build on macOS and Linux;
the device app needs Xcode and Apple devices.

**Contributions.** New policies are welcome as pull requests: a policy file in Sources/CaveCore, a case
in PolicyFactory, and a config (README, "Plug in your own policy"). New judges can be added by producing
an Evidence Bank with `cave-bank bank` for the same crops and prompt.

**Planned period.** The authors plan to maintain the release for at least three years after publication
(until 2030), and the Zenodo copy is permanent.
