# CPU audit of the two external tests

The script uses NumPy and the Python standard library. It has no GPU or training dependencies. From Direct_Ordering, the self-test works offline and reads no data files.

~~~sh
python -B validation/cpu.py --self-test
~~~

After unlocking the panel outcomes and writing all ten test tables, run the complete audit.

~~~sh
python -B validation/cpu.py
~~~

For an individual completed panel, pass `--panel Fresh` or `--panel Newsite`. Keep assertions enabled. The script needs each panel's inventory.csv, banks/*.npz, local/{panel}_{fold}_{ref,orders}.npz, their JSON digest manifests under results/, and results/test_{panel}_{fold}.csv. The audit writes only validation/audit_{panel}.json, with counts, file hashes and maximum discrepancies. A nonzero exit indicates a failed or incomplete check. Compare the digests with the current input files before reusing an earlier report.

Every ordering must be a permutation of the 20 native IDs. If a label appears in both archives its arrays must match exactly. The audit rebuilds Score by descending score and HYPER_FPS by initiating with the highest score and repeatedly taking the candidate farthest from the nearest selected endpoint. The lowest native ID breaks all ties.

For each window, C is the mean displacement error (ADE) of the prefix candidate with minimum final displacement error (FDE). F and A are independent FDE and ADE minima. All three are in metres, averaged equally over budgets 5 to 20. The event behind pct10 requires at least one strictly later C value more than 0.10 m above an earlier C. A window contributes either 0 or 100 to this percentage.

Primary CSV rows must match the exact method and group grid in every fit. Each group is reconstructed from its own bank. Group sizes must match exactly, and each of the four values must agree within 1e-10 absolute units. The audit never combines group means, prediction fits, seeds or sites. Other subsets, significance tests and learning procedures are outside this check.
