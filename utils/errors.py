

def optional_result(errors, label, operation):
    try:
        return operation()
    except ImportError:
        # A missing library is a setup error: stop the run instead of recording it.
        raise
    except Exception as error:
        errors.append(label + ": " + str(error))
        return None
