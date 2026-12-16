from pathlib import Path

eddie_scratch = Path("/exports/eddie/scratch/s2155699/ephys")

eddie_datastore = Path("/exports/cmvm/datastore/sbms/groups/INCR-NolanLab/ActiveProjects/Yiming/NWR1")

eddie_input = eddie_scratch / "input" / "NWR1" / "processed"
# analysis staging in destination on eddie: ramps, decoder, glm_hmm, anchoring

local_project = Path(
    "/Volumes/INCR-NolanLab/ActiveProjects/Yiming/NWR1"
)

eddie_datastore_nwb_path = eddie_datastore / "processed"

local_nwb_path = local_project / "processed"

local_ramps_classification_csv_path = local_project / "analysis/" / "ramps" / "combined" / "ramps_classification.csv"