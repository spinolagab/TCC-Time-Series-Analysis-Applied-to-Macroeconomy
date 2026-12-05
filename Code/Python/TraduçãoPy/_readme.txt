The zip folder contains the replication files of Berger, Richter & Wong (2022), “A Unified Approach for Jointly Estimating the Business and Financial Cycle, and the Role of Financial Factors”, Journal of Economic Dynamics and Control. The MATLAB code will reproduce all the key results from the paper. You will need the parallel computing toolbox to generate certain results (see below).

Figures 1-5 are relatively straightforward and routinely generate. The computing time for these is trivial (probably less than half a minute)

Figures 6-8 and Table 1 are computationally intensive and will require the parallel computing toolbox. Select the relevant options when prompted if you do not want to generate these.

Figures 6 and 8, and Table 1 require structural identification where the narrative sign restriction procedure can take a while (about 45 minutes with 8 workers on Benjamin Wong's desktop in Jan 2022)

Figure 7 requires evaluating the whole posterior distribution of the impulse response function before implementing the Inoue-Kilian procedure. This can take an extremely long time, once again due to the narrative sign restriction procedure (about 2 days with 8 workers on Benjamin Wong's desktop in Jan 2022).

Note that Figures 6-8 and Table 1 will be quantitatively and qualitatively similar to the results reported in the paper but may not match up perfectly as the sign restrictions algorithm has an element of randomness. This element of randomness is also reflected with the posterior distribution reported in Figure 7.

We cannot be held responsible for any losses which may arise from errors in the code.

If you find errors, please get in touch with us.

If you use the code, please cite the paper.

Tino Berger
Julia Richter
Benjamin Wong

Jan 2022