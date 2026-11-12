class StopRun(Exception):
    pass


def optional_result(errors, label, operation):
    try:
        return operation()
    except (ImportError, StopRun):
        # A missing library or an unusable API key is a setup error: stop the run instead of
        # recording it for every record.
        raise
    except Exception as error:
        errors.append(label + ": " + str(error))
        return None
