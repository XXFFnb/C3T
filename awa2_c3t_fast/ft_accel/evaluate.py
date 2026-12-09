"""Original all16 fixed-final VAL gate, with the verified execution extension."""


def main():
    from .resources import install
    install()
    from .. import evaluate
    original_seal = evaluate.seal_models
    def seal(out, selected_sha):
        result = original_seal(out, selected_sha)
        from .execution import extension_identity
        from ..common import require
        for item in result['models']:
            require(item['receipt']['identity']['execution_extension'] == extension_identity(),
                    'FT execution extension changed after native proof')
        return result
    evaluate.seal_models = seal
    # Install numeric execution only after the original evaluation guard starts.
    original_cache = evaluate.val_cache
    def val_cache(*args, **kwargs):
        from .execution import install
        install()
        return original_cache(*args, **kwargs)
    evaluate.val_cache = val_cache
    evaluate.main()


if __name__ == '__main__':
    main()
