
from typing import Any, Callable, Dict, Optional, Type


class PersianOperatorRegistry:
    """
    Registry for Persian DataFlow operators.

    Operators are registered by their class name by default.
    Custom names can also be provided.
    """

    def __init__(self):
        self._operators: Dict[str, Type] = {}

    def register(
        self,
        operator_class: Optional[Type] = None,
        *,
        name: Optional[str] = None,
    ) -> Callable:
        """
        Register an operator class.

        Supports both styles:

            @OPERATOR_REGISTRY.register()
            class MyOperator:
                ...

            @OPERATOR_REGISTRY.register(name="my_operator")
            class MyOperator:
                ...
        """

        def decorator(cls: Type) -> Type:
            if not isinstance(cls, type):
                raise TypeError("Only classes can be registered as operators.")

            operator_name = name or cls.__name__

            if operator_name in self._operators:
                raise ValueError(
                    f"Operator '{operator_name}' is already registered."
                )

            self._operators[operator_name] = cls
            return cls

        if operator_class is not None:
            return decorator(operator_class)

        return decorator

    def get(self, name: str) -> Type:
        """Get a registered operator class by name."""

        try:
            return self._operators[name]
        except KeyError:
            available = ", ".join(sorted(self._operators)) or "none"
            raise KeyError(
                f"Operator '{name}' is not registered. "
                f"Available operators: {available}"
            ) from None

    def create(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Create an operator instance."""

        operator_class = self.get(name)
        return operator_class(*args, **kwargs)

    def names(self) -> list[str]:
        """Return registered operator names."""

        return sorted(self._operators.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._operators

    def __len__(self) -> int:
        return len(self._operators)


OPERATOR_REGISTRY = PersianOperatorRegistry()
