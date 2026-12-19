"""Compatibility imports for the backend-independent diffGW dataset registry."""

from diffgw.external_data import (
    DATASETS,
    DatasetSpec,
    download_dataset,
    get_dataset,
    main,
    resolve_dataset_path,
)

__all__ = [
    "DATASETS", "DatasetSpec", "download_dataset", "get_dataset", "main",
    "resolve_dataset_path",
]

if __name__ == "__main__":
    raise SystemExit(main())
