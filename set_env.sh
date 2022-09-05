#!/bin/bash
# Path for storing baseline saved models
export SAVED_MODELS_BASELINE=/mount/studenten/projects/mandavsi/baseline/trained_models
# path for storing test outputs
export OUTPUTS_DIR_BASELINE=/mount/studenten/projects/mandavsi/baseline/outputs

# path of pretrained SOLOIST model
export PRE_TRAINED_SOLOIST=/mount/studenten/projects/mandavsi/soloist-pretrained/gtg_pretrained

# create dirs if not exist
mkdir -p ${SAVED_MODELS_BASELINE}
mkdir -p ${OUTPUTS_DIR_BASELINE}
mkdir -p ${PRE_TRAINED_SOLOIST}