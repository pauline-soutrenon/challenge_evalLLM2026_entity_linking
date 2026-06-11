from utils.common import runtime
from utils.common import load_configuration_file, setup_logger
from step_1_NER import main as do_NER
from step_2_NEL import main as do_NEL
from step_3_disambig import main as do_disambig
from step_4_post_process import main as do_postprocess

logger = setup_logger(
    name="pipeline",
    log_file="logs/pipeline.log"
)


@runtime
def main():
    logger.info("### START PIPELINE ###")

    # logger.info("### START STEP 1: NER ###")
    # NER_config = load_configuration_file("config/config_NER.yml")
    # logger.info(f"\tConfiguration: {NER_config}")
    # do_NER(NER_config)
    # logger.info("### END STEP 1: NER ###")
    
    logger.info("### START STEP 2: NEL ###")
    NEL_config = load_configuration_file("config/config_NEL.yml")
    logger.info(f"\tConfiguration: {NEL_config}")
    do_NEL(NEL_config)
    logger.info("### END STEP 2: NEL ###")

    logger.info("### START STEP 3: DISAMBIGUATION ###")
    disambig_config = load_configuration_file("config/config_disambig.yml")
    logger.info(f"\tConfiguration: {disambig_config}")
    do_disambig(disambig_config)
    logger.info("### END STEP 3: DISAMBIGUATION ###")

    logger.info("### START STEP 4 : POST PROCESS ###")
    post_process_config = load_configuration_file("config/config_post_process.yml")
    logger.info(f"\tConfiguration: {post_process_config}")
    do_postprocess(post_process_config)
    logger.info("### END STEP 4 : POST PROCESS ###")

    logger.info("### END PIPELINE ###")


if __name__ == "__main__":
    main()