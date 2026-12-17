# Shared spec for freeze_test_protocol.sh and run_test_protocol.sh (sourced, not executed).
# Screen claims: name under configs/experiments/icml2027/test_protocol/{name}_{validation,test}.json
SCREENS="qwen7b_lookup_wanda04 qwen7b_add_wanda04 llama8b_lookup_wanda06 llama8b_add_wanda07 qwen7b_lookup_awq3
qwen7b_add_awq3 qwen7b_geography_wanda04 qwen7b_celebrities_wanda04"
# Back-patching claims: name|retained|pair T:S|own-task discovery config|foreign-task discovery config
BACKPATCH="llama8b_add_wanda07|0.7|10:16|composition_add_directb_llama31_8b_system_wanda_128_discovery|composition_lookup_llama31_8b_wanda_curve_128_discovery
qwen7b_lookup_wanda04|0.4|14:20|composition_lookup_server_wanda_harsh_128_discovery|composition_add_directb_server_128_discovery
llama8b_lookup_wanda06|0.6|4:12|composition_lookup_llama31_8b_wanda_curve_128_discovery|composition_add_directb_llama31_8b_system_wanda_128_discovery"
SEEDS="11 23 37"
C=configs/experiments/icml2027; P=$C/test_protocol; F=$P/frozen; S=experiments/icml2027
