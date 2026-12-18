# LLM-Guided Tile Selection for Correlative AFM

## Review the experiment

Run python agent/audit.py with Python 3.11+ from the extracted directory. It verifies prompt and response hashes, choice sets, execution and paired comparisons using the standard library. Run python agent/paper.py to check Table 1. Open agent/Replay.html locally for the per-step decisions. No account, model calls, hardware or network access is needed for these checks.

The first round tested separate controllers. Round two used the refined prompts and alternated models. The test uses new initial positions with the refined settings. See records/runs for requests, state batches, executed actions and results. See records/logs for anonymized case IDs and exact numerical prompts and replies. One request can contain multiple trajectories. Counts include 134 recorded action selections across all three rounds. A trace is evidence of a particular run. Independently sampled model replies may differ.

Set MIC_DATA_122 to the absolute folder with the four challenge data subfolders. The cached score_only.json contains the reference tile labels for the original data and is read after acquisition in the new-start study. Do not reuse these labels for other specimens. G is the GP proposal and P is the survey proposal. U rewards uncertainty, V favors spatial diversity and N favors strong neighbors.

From the extracted root, python agent/agent_evidence.py agent/records/runs . regenerates the quantitative figure with NumPy and Matplotlib. With Node installed, node agent/ui_check.cjs agent/Replay.html checks every recorded step against a minimal DOM.

## Optional fresh run on Windows

Use Python 3.11+, Docker Desktop with Linux containers, the Codex npm CLI signed into ChatGPT and Claude Code signed into a Pro or Max account. The archived Claude responses identify claude-opus-5-5. Codex reported the subscription default without a version. Fresh model decisions consume subscription quota and send numerical states to the respective services. No model API key or SDK is used. The numerical worker runs in a container with networking disabled. No microscope is connected.

Use the challenge inputs and run instructions in the parent README. Run the following from the root of the extracted archive, keeping the agent folder beside src. The host requests 7 CPUs and 11 GiB. Results and cached responses are placed in agent-rerun. Use a clean extraction for each independent trial to avoid cache reuse.

    docker build -t microscopy-local17:cpu -f agent/Dockerfile agent
    python agent/recompute.py afm-test

This replays the archived actions on freshly computed states and checks the full trajectory without invoking a model. Exact equality can depend on the CPU and numerical libraries. To request new model choices instead, use a separate clean extraction and run the following commands.

    python agent/decide.py afm-test
    python agent/review.py afm-test

The same commands accept afm-dev or afm-v2 for the earlier protocols. They do not replace records. The output of audit.py and paper.py always refers to archived decisions.
