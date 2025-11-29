import logging

logger = logging.getLogger(__name__)

def run(options, script_name):
    logger.info("execute msdebug %s %s", options, script_name)