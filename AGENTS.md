# Repository Guidelines

## Project Structure & Module Organization

This is a ROS 2 Jazzy `colcon` workspace. First-party Python packages live directly under `src/`; `racerbot_launch` contains shared orchestration. Team code is maintained in the `src/racerbot_a` and `src/racerbot_b` submodules. Other submodules and vendored trees provide drivers and localization; check `docs/git-setup.md` before modifying them. Tests belong in `src/<package>/test/`, launch files in `launch/`, parameters in `config/`, and system documentation in `docs/`. Never edit generated `build/`, `install/`, or `log/` content.

## Project Context

Read `CLAUDE.md` before non-trivial work. It holds the architecture, the build and test workflow, and the physical-car safety rules, and it applies to every agent working here, not only Claude.

## Build, Test, and Development Commands

Run commands from the workspace root:

```bash
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

Use `colcon build --symlink-install --packages-select <pkg>` while iterating; add `--parallel-workers 1` on the Jetson if memory is tight. Launch installed nodes with `ros2 launch <pkg> <file>_launch.py`.

Run tests with ROS sourced and on their own ROS domain, never the car's: sourced, node tests start real driving nodes that join whatever ROS graph they can see. Several packages (`gap_follow`, `pure_pursuit`, `usb_cam_stream`) have test files that import `rclpy`, so unsourced they fail to collect. Full rules: `CLAUDE.md`, "Build, test, run".

```bash
source /opt/ros/jazzy/setup.bash && source install/setup.bash
export ROS_DOMAIN_ID=79 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST   # never the car's graph
python3 -m pytest src/<pkg>/test/ -v                              # one package
colcon test --packages-select <pkg> && colcon test-result --verbose
python3 -m pytest tools/f1tenth_sim/tests/ tools/racerbot_sim/tests/ tools/run_analysis/tests/ -q   # the tool suites
```

`tools/dev/rostest.sh <paths>` does the sourcing and the domain for you.

## Coding Style & Naming Conventions

Use four-space indentation and PEP 8 for Python: `snake_case` functions/modules, `PascalCase` classes, and `UPPER_CASE` constants. Keep ROS wiring in node modules and extract reusable logic into ROS-free modules. C++ should match adjacent ROS 2 style and compile with `-Wall -Wextra -Wpedantic`. Use `<feature>_node.py`, `<feature>_launch.py`, and matching YAML names. No repository-wide autoformatter is configured; preserve local style.

## Testing & Safety

Use pytest and ament lint; name Python tests `test_*.py`. Add tests for non-trivial control math, parsing, and regressions. There is no numeric coverage threshold. Test work follows [TEST_QUALITY_STANDARDS.md](TEST_QUALITY_STANDARDS.md), summarized in `CLAUDE.md`'s "Test Quality" section: prove each new test can fail, and never weaken a test to make a suite pass. Drive publishers must retain the LB deadman check, and every node that can publish a drive command needs its own four deadman deny-path tests (`CLAUDE.md`, "Standing requirement — the LB deadman"). Follow `docs/writing-your-own-node.md`: static checks, wheels off the ground, then low-speed floor testing. Never disable `enable_deadman` unilaterally.

## Commit & Pull Request Guidelines

Write short, imperative commit subjects; history uses both plain subjects (`Add ...`) and scoped prefixes (`feat:`, `docs:`, `chore:`). Keep each commit cohesive. Pull requests should describe affected packages and safety impact, link relevant issues, list exact test commands/results, and include screenshots for dashboard changes. For submodule work, commit inside the submodule first, then update the parent pointer explicitly.
