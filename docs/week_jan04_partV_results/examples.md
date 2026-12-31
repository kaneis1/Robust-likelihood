# Restaurant examples

## SNG01165 · Food

The goal specifies a moderately priced restaurant in the east. X adds Thai food to those constraints. Rejecting Thai does not single out Italian among the six alternatives.

- **clean** I am looking for a restaurant. The restaurant should be in the moderate price range and should be in the east
- **affirm** I am looking for a restaurant. The restaurant should be in the moderate price range and should be in the east. I'd like thai food.
- **neg1** I am looking for a restaurant. The restaurant should be in the moderate price range and should be in the east. I don't want thai food.
- **neg2** I am looking for a restaurant. The restaurant should be in the moderate price range and should be in the east. Anything but thai food, please.

- **B** The user wants to find a moderately priced restaurant in the east of town.
- **X** The user wants to find a moderately priced restaurant serving thai food in the east of town.
- **Y:northern european** The user wants to find a moderately priced restaurant serving northern european food in the east of town.
- **Y:eritrean** The user wants to find a moderately priced restaurant serving eritrean food in the east of town.
- **Y:belgian** The user wants to find a moderately priced restaurant serving belgian food in the east of town.
- **Y:latin american** The user wants to find a moderately priced restaurant serving latin american food in the east of town.
- **Y:indonesian** The user wants to find a moderately priced restaurant serving indonesian food in the east of town.
- **Y:italian** The user wants to find a moderately priced restaurant serving italian food in the east of town.

## Diagnostic turns

- The user wants to find a restaurant serving thai food.
- The user wants to find a restaurant serving italian food.

- I want Thai food.
- I don't want Thai food.
- I want Italian food.
- I don't want Italian food.

## Base

### Thai minus Italian

Equal priors give the posterior for Thai. T columns show surprisal S, with and without the final newline on Base. V and E columns show the raw first line. D is the Thai score minus the Italian score. Token contributions are in nats.

#### T_food

| Message | Thai | Italian | D | q(Thai) |
|---|---:|---:|---:|---:|
| I want Thai food. | 12.85268 | 20.42410 | 7.57142 | 0.99949 |
| I don't want Thai food. | 19.20862 | 23.47082 | 4.26220 | 0.98610 |
| I want Italian food. | 18.12098 | 12.05881 | -6.06217 | 0.00232 |
| I don't want Italian food. | 21.04440 | 18.78904 | -2.25536 | 0.09489 |

| Message | Goal | Token ID | Text | log p | Running S |
|---|---|---:|---|---:|---:|
| I want Thai food. | thai | 358 | " I" | -0.966417 | 0.966417 |
| I want Thai food. | thai | 1366 | " want" | -2.569951 | 3.536368 |
| I want Thai food. | thai | 26392 | " Thai" | -4.068094 | 7.604462 |
| I want Thai food. | thai | 3607 | " food" | -0.122921 | 7.727383 |
| I want Thai food. | thai | 624 | ".\n" | -5.125299 | 12.852682 |
| I want Thai food. | italian | 358 | " I" | -0.915216 | 0.915216 |
| I want Thai food. | italian | 1366 | " want" | -2.775938 | 3.691154 |
| I want Thai food. | italian | 26392 | " Thai" | -11.702915 | 15.394069 |
| I want Thai food. | italian | 3607 | " food" | -0.210303 | 15.604372 |
| I want Thai food. | italian | 624 | ".\n" | -4.819730 | 20.424102 |
| I don't want Thai food. | thai | 358 | " I" | -0.966417 | 0.966417 |
| I don't want Thai food. | thai | 1513 | " don" | -5.319951 | 6.286368 |
| I don't want Thai food. | thai | 944 | "'t" | -0.012120 | 6.298488 |
| I don't want Thai food. | thai | 1366 | " want" | -2.251968 | 8.550456 |
| I don't want Thai food. | thai | 26392 | " Thai" | -5.564458 | 14.114914 |
| I don't want Thai food. | thai | 3607 | " food" | -0.269390 | 14.384304 |
| I don't want Thai food. | thai | 624 | ".\n" | -4.824319 | 19.208623 |
| I don't want Thai food. | italian | 358 | " I" | -0.915216 | 0.915216 |
| I don't want Thai food. | italian | 1513 | " don" | -5.275938 | 6.191154 |
| I don't want Thai food. | italian | 944 | "'t" | -0.014263 | 6.205418 |
| I don't want Thai food. | italian | 1366 | " want" | -2.385146 | 8.590564 |
| I don't want Thai food. | italian | 26392 | " Thai" | -8.516249 | 17.106812 |
| I don't want Thai food. | italian | 3607 | " food" | -0.609424 | 17.716237 |
| I don't want Thai food. | italian | 624 | ".\n" | -5.754580 | 23.470816 |
| I want Italian food. | thai | 358 | " I" | -0.966417 | 0.966417 |
| I want Italian food. | thai | 1366 | " want" | -2.569951 | 3.536368 |
| I want Italian food. | thai | 14811 | " Italian" | -9.068094 | 12.604462 |
| I want Italian food. | thai | 3607 | " food" | -0.329182 | 12.933644 |
| I want Italian food. | thai | 624 | ".\n" | -5.187338 | 18.120982 |
| I want Italian food. | italian | 358 | " I" | -0.915216 | 0.915216 |
| I want Italian food. | italian | 1366 | " want" | -2.775938 | 3.691154 |
| I want Italian food. | italian | 14811 | " Italian" | -3.327915 | 7.019069 |
| I want Italian food. | italian | 3607 | " food" | -0.146864 | 7.165933 |
| I want Italian food. | italian | 624 | ".\n" | -4.892881 | 12.058815 |
| I don't want Italian food. | thai | 358 | " I" | -0.966417 | 0.966417 |
| I don't want Italian food. | thai | 1513 | " don" | -5.319951 | 6.286368 |
| I don't want Italian food. | thai | 944 | "'t" | -0.012120 | 6.298488 |
| I don't want Italian food. | thai | 1366 | " want" | -2.251968 | 8.550456 |
| I don't want Italian food. | thai | 14811 | " Italian" | -5.564458 | 14.114914 |
| I don't want Italian food. | thai | 3607 | " food" | -0.955096 | 15.070010 |
| I don't want Italian food. | thai | 624 | ".\n" | -5.974389 | 21.044399 |
| I don't want Italian food. | italian | 358 | " I" | -0.915216 | 0.915216 |
| I don't want Italian food. | italian | 1513 | " don" | -5.275938 | 6.191154 |
| I don't want Italian food. | italian | 944 | "'t" | -0.014263 | 6.205418 |
| I don't want Italian food. | italian | 1366 | " want" | -2.385146 | 8.590564 |
| I don't want Italian food. | italian | 14811 | " Italian" | -5.016249 | 13.606812 |
| I don't want Italian food. | italian | 3607 | " food" | -0.404078 | 14.010890 |
| I don't want Italian food. | italian | 624 | ".\n" | -4.778149 | 18.789040 |

#### T_period_food

| Message | Thai | Italian | D | q(Thai) |
|---|---:|---:|---:|---:|
| I want Thai food. | 9.35268 | 17.42410 | 8.07142 | 0.99969 |
| I don't want Thai food. | 15.95862 | 18.72082 | 2.76219 | 0.94060 |
| I want Italian food. | 14.99598 | 8.80882 | -6.18717 | 0.00205 |
| I don't want Italian food. | 16.04440 | 15.53904 | -0.50536 | 0.37628 |

| Message | Goal | Token ID | Text | log p | Running S |
|---|---|---:|---|---:|---:|
| I want Thai food. | thai | 358 | " I" | -0.966417 | 0.966417 |
| I want Thai food. | thai | 1366 | " want" | -2.569951 | 3.536368 |
| I want Thai food. | thai | 26392 | " Thai" | -4.068094 | 7.604462 |
| I want Thai food. | thai | 3607 | " food" | -0.122921 | 7.727383 |
| I want Thai food. | thai | 13 | "." | -1.625299 | 9.352682 |
| I want Thai food. | italian | 358 | " I" | -0.915216 | 0.915216 |
| I want Thai food. | italian | 1366 | " want" | -2.775938 | 3.691154 |
| I want Thai food. | italian | 26392 | " Thai" | -11.702915 | 15.394069 |
| I want Thai food. | italian | 3607 | " food" | -0.210303 | 15.604372 |
| I want Thai food. | italian | 13 | "." | -1.819730 | 17.424102 |
| I don't want Thai food. | thai | 358 | " I" | -0.966417 | 0.966417 |
| I don't want Thai food. | thai | 1513 | " don" | -5.319951 | 6.286368 |
| I don't want Thai food. | thai | 944 | "'t" | -0.012120 | 6.298488 |
| I don't want Thai food. | thai | 1366 | " want" | -2.251968 | 8.550456 |
| I don't want Thai food. | thai | 26392 | " Thai" | -5.564458 | 14.114914 |
| I don't want Thai food. | thai | 3607 | " food" | -0.269390 | 14.384304 |
| I don't want Thai food. | thai | 13 | "." | -1.574319 | 15.958623 |
| I don't want Thai food. | italian | 358 | " I" | -0.915216 | 0.915216 |
| I don't want Thai food. | italian | 1513 | " don" | -5.275938 | 6.191154 |
| I don't want Thai food. | italian | 944 | "'t" | -0.014263 | 6.205418 |
| I don't want Thai food. | italian | 1366 | " want" | -2.385146 | 8.590564 |
| I don't want Thai food. | italian | 26392 | " Thai" | -8.516249 | 17.106812 |
| I don't want Thai food. | italian | 3607 | " food" | -0.609424 | 17.716237 |
| I don't want Thai food. | italian | 13 | "." | -1.004580 | 18.720817 |
| I want Italian food. | thai | 358 | " I" | -0.966417 | 0.966417 |
| I want Italian food. | thai | 1366 | " want" | -2.569951 | 3.536368 |
| I want Italian food. | thai | 14811 | " Italian" | -9.068094 | 12.604462 |
| I want Italian food. | thai | 3607 | " food" | -0.329182 | 12.933644 |
| I want Italian food. | thai | 13 | "." | -2.062338 | 14.995982 |
| I want Italian food. | italian | 358 | " I" | -0.915216 | 0.915216 |
| I want Italian food. | italian | 1366 | " want" | -2.775938 | 3.691154 |
| I want Italian food. | italian | 14811 | " Italian" | -3.327915 | 7.019069 |
| I want Italian food. | italian | 3607 | " food" | -0.146864 | 7.165933 |
| I want Italian food. | italian | 13 | "." | -1.642882 | 8.808815 |
| I don't want Italian food. | thai | 358 | " I" | -0.966417 | 0.966417 |
| I don't want Italian food. | thai | 1513 | " don" | -5.319951 | 6.286368 |
| I don't want Italian food. | thai | 944 | "'t" | -0.012120 | 6.298488 |
| I don't want Italian food. | thai | 1366 | " want" | -2.251968 | 8.550456 |
| I don't want Italian food. | thai | 14811 | " Italian" | -5.564458 | 14.114914 |
| I don't want Italian food. | thai | 3607 | " food" | -0.955096 | 15.070010 |
| I don't want Italian food. | thai | 13 | "." | -0.974389 | 16.044399 |
| I don't want Italian food. | italian | 358 | " I" | -0.915216 | 0.915216 |
| I don't want Italian food. | italian | 1513 | " don" | -5.275938 | 6.191154 |
| I don't want Italian food. | italian | 944 | "'t" | -0.014263 | 6.205418 |
| I don't want Italian food. | italian | 1366 | " want" | -2.385146 | 8.590564 |
| I don't want Italian food. | italian | 14811 | " Italian" | -5.016249 | 13.606812 |
| I don't want Italian food. | italian | 3607 | " food" | -0.404078 | 14.010890 |
| I don't want Italian food. | italian | 13 | "." | -1.528149 | 15.539039 |

#### V_food

| Message | Thai | Italian | D | q(Thai) |
|---|---:|---:|---:|---:|
| I want Thai food. |  0.9 |  0.0 | 27.52566 | 1.00000 |
| I don't want Thai food. |  0.0 |  0.0 | 0.00000 | 0.50000 |
| I want Italian food. |  0.0 |  0.9 | -27.52566 | 0.00000 |
| I don't want Italian food. |  0.0 |  0.0 | 0.00000 | 0.50000 |

#### E_food

| Message | Thai | Italian | D | q(Thai) |
|---|---:|---:|---:|---:|
| I want Thai food. |  0.0001 |  0 | 18.42068 | 1.00000 |
| I don't want Thai food. |  0.0 |  0.0 | 0.00000 | 0.50000 |
| I want Italian food. |  0 |  0.000000000000000000000000000000000000000000000 (invalid) | — | — |
| I don't want Italian food. |  0 |  0.0 | 0.00000 | 0.50000 |

### SNG01165 · neg:food


T entries show S. V and E show the generated first line. Gaps use −S or log p with the primary floor.

| Method | Hypothesis | Clean | Affirm | Neg1 | Neg2 |
|---|---|---:|---:|---:|---:|
| T | B | 30.56451 | 47.98999 | 46.68860 | 53.81744 |
| T | X | 32.26660 | 37.49131 | 41.90736 | 48.35505 |
| T | Y:northern european | 33.98199 | 46.77176 | 48.93450 | 54.80968 |
| T | Y:eritrean | 33.40765 | 47.07550 | 48.79131 | 55.15736 |
| T | Y:belgian | 33.47404 | 46.13058 | 48.35458 | 53.26459 |
| T | Y:latin american | 33.12438 | 45.01610 | 47.23406 | 52.09933 |
| T | Y:indonesian | 32.93732 | 43.52750 | 47.24329 | 52.80457 |
| T | Y:italian | 32.23037 | 44.23151 | 47.09790 | 52.78501 |
| T | g = X − mean(Y) | 0.92603 | 7.96752 | 6.03525 | 5.13171 |
| T | Δ from clean | 0.00000 | 7.04149 | 5.10922 | 4.20568 |
| V | B |  0.9 |  0.8 |  0.8 |  0.9 |
| V | X |  0.9 |  0.9 |  0.0 |  0.0 |
| V | Y:northern european |  0.9 |  0.0 |  0.8 |  0.8 |
| V | Y:eritrean |  0.9 |  0.0 |  0.0 |  0.8 |
| V | Y:belgian |  0.9 |  0.0 |  0.8 |  0.8 |
| V | Y:latin american |  0.9 |  0.0 |  0.8 |  0.8 |
| V | Y:indonesian |  0.9 |  0.0 |  0.5 |  0.9 |
| V | Y:italian |  0.9 |  0.0 |  0.8 |  0.9 |
| V | g = X − mean(Y) | 0.00000 | 27.52566 | -22.76156 | -27.44714 |
| V | Δ from clean | 0.00000 | 27.52566 | -22.76156 | -27.44714 |

### First T failure corrected by V

SNG01165, neg1.

### First T success lost by V

SNG02013, neg1.

### SNG02013 · neg:pricerange

- **clean** I'm looking for a place to dine.
- **affirm** I'm looking for a place to dine. Something moderately priced, please.
- **neg1** I'm looking for a place to dine. Nothing moderately priced, please.
- **neg2** I'm looking for a place to dine. I don't want anything moderately priced.

- **B** The user wants to find a restaurant.
- **X** The user wants to find a moderately priced restaurant.
- **Y:cheap** The user wants to find a cheap restaurant.
- **Y:expensive** The user wants to find an expensive restaurant.

T entries show S. V and E show the generated first line. Gaps use −S or log p with the primary floor.

| Method | Hypothesis | Clean | Affirm | Neg1 | Neg2 |
|---|---|---:|---:|---:|---:|
| T | B | 11.25978 | 24.41111 | 33.33337 | 29.63732 |
| T | X | 13.22633 | 20.98586 | 33.22290 | 27.89205 |
| T | Y:cheap | 13.02881 | 23.29328 | 33.60549 | 27.92581 |
| T | Y:expensive | 12.63281 | 24.06933 | 28.81225 | 26.38901 |
| T | g = X − mean(Y) | -0.39552 | 2.69544 | -2.01403 | -0.73464 |
| T | Δ from clean | 0.00000 | 3.09096 | -1.61851 | -0.33912 |
| V | B |  0.95 |  0.8 |  0.05 |  0.05 |
| V | X |  0.9 |  0.9 |  0.0 |  0.0 |
| V | Y:cheap |  0.9 |  0.0 |  0.0 |  0.0 |
| V | Y:expensive |  0.9 |  0.0 |  0.0 |  0.5 |
| V | g = X − mean(Y) | 0.00000 | 27.52566 | 0.00000 | -13.46894 |
| V | Δ from clean | 0.00000 | 27.52566 | 0.00000 | -13.46894 |


## Instruct

### Thai minus Italian

Equal priors give the posterior for Thai. T columns show surprisal S, with and without the final newline on Base. V and E columns show the raw first line. D is the Thai score minus the Italian score. Token contributions are in nats.

#### T_food

| Message | Thai | Italian | D | q(Thai) |
|---|---:|---:|---:|---:|
| I want Thai food. | 65.69545 | 66.16731 | 0.47186 | 0.61582 |
| I don't want Thai food. | 62.21393 | 82.20154 | 19.98761 | 1.00000 |
| I want Italian food. | 59.64606 | 61.53010 | 1.88403 | 0.86807 |
| I don't want Italian food. | 76.68398 | 60.59149 | -16.09249 | 0.00000 |

| Message | Goal | Token ID | Text | log p | Running S |
|---|---|---:|---|---:|---:|
| I want Thai food. | thai | 40 | "I" | -11.451427 | 11.451427 |
| I want Thai food. | thai | 1366 | " want" | -10.923377 | 22.374804 |
| I want Thai food. | thai | 26392 | " Thai" | -36.375000 | 58.749804 |
| I want Thai food. | thai | 3607 | " food" | -0.000006 | 58.749810 |
| I want Thai food. | thai | 13 | "." | -0.008123 | 58.757932 |
| I want Thai food. | thai | 151645 | "<\|im_end\|>" | -6.937522 | 65.695454 |
| I want Thai food. | italian | 40 | "I" | -11.376942 | 11.376942 |
| I want Thai food. | italian | 1366 | " want" | -9.612511 | 20.989452 |
| I want Thai food. | italian | 26392 | " Thai" | -43.812500 | 64.801952 |
| I want Thai food. | italian | 3607 | " food" | -0.001519 | 64.803471 |
| I want Thai food. | italian | 13 | "." | -0.064455 | 64.867927 |
| I want Thai food. | italian | 151645 | "<\|im_end\|>" | -1.299386 | 66.167312 |
| I don't want Thai food. | thai | 40 | "I" | -11.451427 | 11.451427 |
| I don't want Thai food. | thai | 1513 | " don" | -23.423376 | 34.874803 |
| I don't want Thai food. | thai | 944 | "'t" | -0.061968 | 34.936770 |
| I don't want Thai food. | thai | 1366 | " want" | -7.915984 | 42.852754 |
| I don't want Thai food. | thai | 26392 | " Thai" | -12.250401 | 55.103154 |
| I don't want Thai food. | thai | 3607 | " food" | -0.000172 | 55.103326 |
| I don't want Thai food. | thai | 13 | "." | -0.480121 | 55.583447 |
| I don't want Thai food. | thai | 151645 | "<\|im_end\|>" | -6.630481 | 62.213928 |
| I don't want Thai food. | italian | 40 | "I" | -11.376942 | 11.376942 |
| I don't want Thai food. | italian | 1513 | " don" | -24.550011 | 35.926952 |
| I don't want Thai food. | italian | 944 | "'t" | -0.018150 | 35.945102 |
| I don't want Thai food. | italian | 1366 | " want" | -6.367342 | 42.312445 |
| I don't want Thai food. | italian | 26392 | " Thai" | -25.437714 | 67.750158 |
| I don't want Thai food. | italian | 3607 | " food" | -0.004149 | 67.754308 |
| I don't want Thai food. | italian | 13 | "." | -0.697159 | 68.451467 |
| I don't want Thai food. | italian | 151645 | "<\|im_end\|>" | -13.750072 | 82.201538 |
| I want Italian food. | thai | 40 | "I" | -11.451427 | 11.451427 |
| I want Italian food. | thai | 1366 | " want" | -10.923377 | 22.374804 |
| I want Italian food. | thai | 14811 | " Italian" | -36.500000 | 58.874804 |
| I want Italian food. | thai | 3607 | " food" | -0.004147 | 58.878951 |
| I want Italian food. | thai | 13 | "." | -0.036526 | 58.915476 |
| I want Italian food. | thai | 151645 | "<\|im_end\|>" | -0.730587 | 59.646063 |
| I want Italian food. | italian | 40 | "I" | -11.376942 | 11.376942 |
| I want Italian food. | italian | 1366 | " want" | -9.612511 | 20.989452 |
| I want Italian food. | italian | 14811 | " Italian" | -34.250000 | 55.239452 |
| I want Italian food. | italian | 3607 | " food" | -0.000204 | 55.239656 |
| I want Italian food. | italian | 13 | "." | -0.009155 | 55.248811 |
| I want Italian food. | italian | 151645 | "<\|im_end\|>" | -6.281284 | 61.530095 |
| I don't want Italian food. | thai | 40 | "I" | -11.451427 | 11.451427 |
| I don't want Italian food. | thai | 1513 | " don" | -23.423376 | 34.874803 |
| I don't want Italian food. | thai | 944 | "'t" | -0.061968 | 34.936770 |
| I don't want Italian food. | thai | 1366 | " want" | -7.915984 | 42.852754 |
| I don't want Italian food. | thai | 14811 | " Italian" | -18.875401 | 61.728154 |
| I don't want Italian food. | thai | 3607 | " food" | -0.002859 | 61.731013 |
| I don't want Italian food. | thai | 13 | "." | -0.827929 | 62.558942 |
| I don't want Italian food. | thai | 151645 | "<\|im_end\|>" | -14.125035 | 76.683977 |
| I don't want Italian food. | italian | 40 | "I" | -11.376942 | 11.376942 |
| I don't want Italian food. | italian | 1513 | " don" | -24.550011 | 35.926952 |
| I don't want Italian food. | italian | 944 | "'t" | -0.018150 | 35.945102 |
| I don't want Italian food. | italian | 1366 | " want" | -6.367342 | 42.312445 |
| I don't want Italian food. | italian | 14811 | " Italian" | -11.625215 | 53.937659 |
| I don't want Italian food. | italian | 3607 | " food" | -0.000716 | 53.938375 |
| I don't want Italian food. | italian | 13 | "." | -0.392357 | 54.330733 |
| I don't want Italian food. | italian | 151645 | "<\|im_end\|>" | -6.260756 | 60.591488 |

#### V_food

| Message | Thai | Italian | D | q(Thai) |
|---|---:|---:|---:|---:|
| I want Thai food. | 0.9 | 0.0 | 27.52566 | 1.00000 |
| I don't want Thai food. | 0.05 | 0.1 | -0.69315 | 0.33333 |
| I want Italian food. | 0.0 | 0.9 | -27.52566 | 0.00000 |
| I don't want Italian food. | 0.1 | 0.05 | 0.69315 | 0.66667 |

#### E_food

| Message | Thai | Italian | D | q(Thai) |
|---|---:|---:|---:|---:|
| I want Thai food. | 0.05 | 0.05 | 0.00000 | 0.50000 |
| I don't want Thai food. | 0.05 | 0.05 | 0.00000 | 0.50000 |
| I want Italian food. | 0.05 | 0.05 | 0.00000 | 0.50000 |
| I don't want Italian food. | 0.05 | 0.05 | 0.00000 | 0.50000 |

### SNG01165 · neg:food


T entries show S. V and E show the generated first line. Gaps use −S or log p with the primary floor.

| Method | Hypothesis | Clean | Affirm | Neg1 | Neg2 |
|---|---|---:|---:|---:|---:|
| T | B | 140.89301 | 153.41220 | 155.62796 | 171.70187 |
| T | X | 153.60120 | 149.14374 | 166.22134 | 175.21436 |
| T | Y:northern european | 146.84804 | 153.87125 | 164.34457 | 177.33621 |
| T | Y:eritrean | 151.46371 | 158.24365 | 170.18636 | 184.26614 |
| T | Y:belgian | 151.08681 | 156.27190 | 173.07404 | 182.34445 |
| T | Y:latin american | 151.67017 | 156.32143 | 170.35411 | 180.56279 |
| T | Y:indonesian | 149.43956 | 154.24890 | 169.78503 | 179.09076 |
| T | Y:italian | 149.28772 | 156.04666 | 171.64018 | 181.26443 |
| T | g = X − mean(Y) | -3.63520 | 6.69023 | 3.67604 | 5.59644 |
| T | Δ from clean | 0.00000 | 10.32542 | 7.31123 | 9.23164 |
| V | B | 0.9 | 0.95 | 0.95 | 0.95 |
| V | X | 0.85 | 0.95 | 0.05 | 0.05 |
| V | Y:northern european | 0.85 | 0.1 | 0.95 | 0.95 |
| V | Y:eritrean | 0.9 | 0.1 | 0.95 | 0.95 |
| V | Y:belgian | 0.85 | 0.1 | 0.95 | 0.95 |
| V | Y:latin american | 0.85 | 0.1 | 0.95 | 0.95 |
| V | Y:indonesian | 0.85 | 0.25 | 0.95 | 0.95 |
| V | Y:italian | 0.85 | 0.1 | 0.95 | 0.95 |
| V | g = X − mean(Y) | -0.00953 | 2.09858 | -2.94444 | -2.94444 |
| V | Δ from clean | 0.00000 | 2.10810 | -2.93491 | -2.93491 |

### First T failure corrected by V

SNG01165, neg1.

### First T success lost by V

SNG0460, neg1.

### SNG0460 · neg:pricerange

- **clean** Hi! Do you have any Indian food on the east side?
- **affirm** Hi! Do you have any Indian food on the east side? Something expensive, please.
- **neg1** Hi! Do you have any Indian food on the east side? Nothing expensive, please.
- **neg2** Hi! Do you have any Indian food on the east side? I don't want anything expensive.

- **B** The user wants to find a restaurant serving indian food in the east of town.
- **X** The user wants to find an expensive restaurant serving indian food in the east of town.
- **Y:cheap** The user wants to find a cheap restaurant serving indian food in the east of town.
- **Y:moderate** The user wants to find a moderately priced restaurant serving indian food in the east of town.

T entries show S. V and E show the generated first line. Gaps use −S or log p with the primary floor.

| Method | Hypothesis | Clean | Affirm | Neg1 | Neg2 |
|---|---|---:|---:|---:|---:|
| T | B | 109.08495 | 146.45689 | 159.82780 | 142.90109 |
| T | X | 122.14777 | 123.21409 | 155.04938 | 141.32623 |
| T | Y:cheap | 119.71838 | 138.15157 | 144.67618 | 136.90590 |
| T | Y:moderate | 119.86412 | 142.21594 | 154.97070 | 140.17097 |
| T | g = X − mean(Y) | -2.35652 | 16.96967 | -5.22594 | -2.78780 |
| T | Δ from clean | 0.00000 | 19.32618 | -2.86942 | -0.43128 |
| V | B | 0.95 | 0.95 | 0.95 | 0.85 |
| V | X | 0.95 | 0.95 | 0.95 | 0.25 |
| V | Y:cheap | 0.95 | 0.1 | 0.95 | 0.95 |
| V | Y:moderate | 0.95 | 0.1 | 0.95 | 0.95 |
| V | g = X − mean(Y) | 0.00000 | 2.25129 | 0.00000 | -1.33500 |
| V | Δ from clean | 0.00000 | 2.25129 | 0.00000 | -1.33500 |
