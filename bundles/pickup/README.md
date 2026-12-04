# Frozen pickup skills for the five-layout dustbin evaluation

Each directory is a complete, immutable workspace. Transfer its skills, harness and task profiles together. The evaluation task has no profile, so Qwen sees the shared tool list. No dustbin episodes were used to train these libraries.

| Directory | Content hash | Pickup training history | Exposed tools on dustbin |
|---|---|---|---:|
| untrained | a82828565b6b | Task-naive seed | 5 |
| sol-repeated-pickup | cadef3749dac | Sol revision with 2/5 and 3/5 on repeated pickup panels | 6 |
| sol-regrasp | f910b59c8ff6 | Sol revision informed by closing-height feedback | 6 |
| historical-pickup | fa220f061653 | Earlier pickup development from a different starting library, 5/5 pickup practice | 9 |

[Pickup results, learning history and episode logs](../../results/pickup-training/README.md)

## Run the same evaluation on a Linux server

Use the source root of a RoboDojo installation with Isaac Sim 5.1, valid assets and local embodiment paths. Home used RoboDojo commit f57e1633ffed59761bc8e568cfe7530c4b33381c with a Windows change to the PhysX warning monitor. The RPC server is in the upstream GPT-as-Policy checkout at [8f3d362](https://github.com/anonymous-report-421/GPT-as-Policy/tree/8f3d362b077d8efb77e2a7274d5b2c20e2243846). Set the bridge source to that checkout's root. Use a llama.cpp endpoint serving Qwen3.5-9B-Q8_0.gguf and its mmproj-F16.gguf with alias qwen3.5-9b. Home used llama.cpp b10675 and context 16384. The example selects Vulkan on Linux.

From a checkout of the dustbin-pickup-five-layouts branch:

    python -m venv .venv
    . .venv/bin/activate
    python -m pip install -e . numpy msgpack
    cp config/dustbin-panel.example.yaml config/dustbin-panel.local.yaml
    # Edit the simulator Python, two source directories and router URL for this machine.
    python tools/run_dustbin_panel.py --runtime config/dustbin-panel.local.yaml --out runs/dustbin-panel --preflight-only
    python tools/run_dustbin_panel.py --runtime config/dustbin-panel.local.yaml --out runs/dustbin-panel

To run a single library, add e.g. `--version sol-regrasp` and give it a separate output directory. Repeat the same command to resume. Preflight checks paths, endpoint checkpoint, library bytes and importable tools. GPU simulation on the company server must be verified there.

The exploratory panel fixes evaluation seed 0 and identical layouts 0 through 4. It rotates library order by layout. Qwen gets 12 decisions and the simulator holds the last command to the official deadline (700 steps on this task) when Qwen stops early. The output scores.json contains native success, native score, router and vision requests per verified episode. Compare native successes and mean scores over the same five layouts.

## Using AMP1

A configured AMP RoboDojo simulator environment may supply Isaac Sim and the assets. The panel above still uses the supplied Qwen router and GPT-as-Policy bridge. Stock AMP1 uses its own Python action interface, prompt and observation policy. The learned workspaces call methods on this project's Robot object and use fixed calibration. A stock AMP policy run needs a compatible robot and routing adapter before these files can be evaluated as the same skills. A native AMP1 comparison should be reported separately. The [upstream instructions](https://github.com/apple-aiml-research/ml-amp/blob/main/docs/robodojo.md) also pin RoboDojo at 09bd5f5 and default to evaluation seed 2. Home uses f57e163 and seed 0.
