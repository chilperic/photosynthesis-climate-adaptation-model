# Corrected physics in 0.3.0

Results made with 0.2.0 or earlier must be run again. These errors changed them:

1. The heat balance read the boundary temperature in kelvin as degrees Celsius, so every climate was held at 45 °C.
2. `k_c`, `k_o` and `k_p` are given in µbar and were used as µmol m⁻³. They are now converted.
3. The bundle-sheath rate used `k_c` where the oxygen constant `k_o` belongs, and one ratio in the quadratic was inverted.
4. Negative rates were raised to a small positive value, so a leaf with closed pores gained carbon. Net rates may now be negative.
5. Mesophyll respiration was counted twice.
6. The humidity of the air was computed from the temperature of the leaf.
7. The conductance to water vapour was used for CO2. CO2 diffuses 1.6 times more slowly.
8. One output was scaled by 10⁶ too much.
9. The solver used one starting point and could stop at a local optimum. It now tries several.

Tests for these points are in `tests/test_physics.py`. The model has still not been validated against measurements, and the presets are not fitted values.
