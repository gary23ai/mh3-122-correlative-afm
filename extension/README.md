# Learning experiment for problem 1.22

With all 100 cells available, survey ranking reached three of the five target tiles after 4, 14, 7 and 5 measurements across the four fields. The online Gaussian process needed 4, 10, 5 and 5. A control that permuted purchased relief values needed 5, 14, 6 and 13. The gains depend on placement. After a vertical shift of −15% of the search radius, the agent on fine polymer had two hits in 20 queries while the survey ranking had four.

## Evaluation design

The agent can visit all 100 grid cells. A tile outside the reference footprint still costs a query. The original top five remain hidden until scoring. We record twenty measurements per trajectory, including runs with opposite coordinate shifts of 15% of the search radius along each axis. These are stress tests of the same four images.

The first three queries use survey spread. The agent then fits the residual between measured relief rank and predicted rank on visited tiles, updating the fit each time the registration changes. It uses a Gaussian process with a kernel over grid positions and current survey rank. The four arms use unadjusted ranking, posterior mean, mean plus one quarter of the posterior standard deviation, or the mean after permuting only the purchased relief values at each step. The last control uses one deterministic permutation sequence. Kernel uncertainty has no external calibration.

In each JSON episode, idx is the zero-based grid index, measured is the revealed relief, z scores the alignment peak and update indicates permission to revise coordinates. The score b3 marks the third hit in hindsight. The agent never uses it to stop. The additional axial stress test shifts one coordinate at a time by 15% of the search radius. A null b3 means fewer than three hits after twenty queries. The release separates the original permutation arm. The rerun places it in the same file as the other three arms. An additional next-action diagnostic permutes the observations 200 times at each of steps 4 through 10, holding the measured history fixed. This comparison does not simulate the subsequent trajectory under those actions.



## Reproduction

Use the CPU environment in the main README. Run the main analysis first. Then, in the same directory, run

~~~bash
bash learn.sh "/absolute/path/to/extracted/data"
~~~

Results go to results/extension/. The files under extension/evidence/ are the archived data products. Run python check_learning.py results/extension to repeat the numeric summary on the new results. These are comparisons on the same acquisitions, with repeated attempts. No external test score is available.
