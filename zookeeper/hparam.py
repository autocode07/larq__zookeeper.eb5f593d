import ast
import re
import collections.abc

try:  # pragma: no cover
    from colorama import Fore

    BLUE, YELLOW, RESET = Fore.BLUE, Fore.YELLOW, Fore.RESET
except ImportError:  # pragma: no cover
    BLUE = YELLOW = RESET = ""

SPLIT_REGEX = re.compile(r",?(\w+)=")

INDENT = "    "


def group(sequence):
    return zip(*[iter(sequence)] * 2)


def str_key_val(key, value, color=True, single_line=False):
    if callable(value):
        value = "<callable>"
    if isinstance(value, HParams):
        if single_line:
            value = repr(value)
        else:
            value = f"\n{INDENT}".join(str(value).split("\n"))
    return f"{BLUE}{key}{RESET}={YELLOW}{value}{RESET}" if color else f"{key}={value}"


class HParams(collections.abc.Mapping):
    """Class to hold a set of immutable hyperparameters as name-value pairs.

    You can override hyperparameter values by calling the `parse()` method, passing a
    string of comma separated `name=value` pairs. This is intended to make it possible
    to override any hyperparameter values from a single command-line flag to which
    the user passes 'hyper-param=value' pairs. It avoids having to define one flag for
    each hyperparameter.

    ```python
    class Hyperparameters(HParams):
        hidden_units = [32, 64, 128]
        learning_rate = 0.1

        @property
        def optimizer(self):
            return tf.keras.optimizers.Adam(self.learning_rate)

    hyper_parameters = Hyperparameters()

    hyper_parameters.parse("learning_rate=0.5,hidden_units=[32, 32, 32]")
    hyper_parameters.learning_rate  # -> 0.5
    hyper_parameters.hidden_units  # -> [32, 32, 32]
    hyper_parameters.optimizer  # -> <tf.keras.optimizers.Adam> with learning rate 0.5
    ```
    """

    _abc_methods = {"get", "items", "keys", "parse", "values"}

    def parse(self, value):
        """Override existing hyperparameter values, parsing new values from a string.

        # Arguments:
        values: String. Comma separated list of `name=value` pairs.

        # Returns:
        The `HParams` instance.

        # Raises:
        ValueError: If `values` cannot be parsed or a hyperparameter in `values`
            doesn't exist.
        """
        if not value:
            return self
    
        # Split by comma and process each name=value pair
        pairs = value.split(',')
    
        for pair in pairs:
            pair = pair.strip()
            if not pair:
                continue
            
            # Split by '=' to get name and value
            if '=' not in pair:
                raise ValueError(f"Invalid format: '{pair}'. Expected 'name=value' format.")
        
            parts = pair.split('=', 1)  # Split only on first '=' to handle values with '='
            if len(parts) != 2:
                raise ValueError(f"Invalid format: '{pair}'. Expected 'name=value' format.")
        
            name, val = parts
            name = name.strip()
            val = val.strip()
        
            if not name:
                raise ValueError(f"Empty parameter name in: '{pair}'")
        
            # Check if hyperparameter exists
            if not hasattr(self, name):
                raise ValueError(f"Hyperparameter '{name}' doesn't exist.")
        
            # Get the current value to determine the type
            current_value = getattr(self, name)
        
            # Convert the string value to the appropriate type
            try:
                if isinstance(current_value, bool):
                    # Handle boolean values specially
                    if val.lower() in ('true', '1', 'yes', 'on'):
                        parsed_val = True
                    elif val.lower() in ('false', '0', 'no', 'off'):
                        parsed_val = False
                    else:
                        raise ValueError(f"Invalid boolean value: '{val}'")
                elif isinstance(current_value, int):
                    parsed_val = int(val)
                elif isinstance(current_value, float):
                    parsed_val = float(val)
                elif isinstance(current_value, str):
                    parsed_val = val
                else:
                    # For other types, try to use the type of the current value
                    parsed_val = type(current_value)(val)
            except (ValueError, TypeError) as e:
                raise ValueError(f"Cannot convert '{val}' to type {type(current_value).__name__} for parameter '{name}': {e}")
        
            # Set the new value
            setattr(self, name, parsed_val)
    
        return self

    def _is_hparam(self, item):
        return item not in self._abc_methods and not item.startswith("_")

    def __iter__(self):
        return (item for item in self.__dir__() if self._is_hparam(item))

    def __getitem__(self, item):
        try:
            if self._is_hparam(item):
                return getattr(self, item)
        except:
            pass
        raise KeyError(item)

    def __len__(self):
        return len(list(self.__iter__()))

    def __setattr__(self, name, value):
        raise AttributeError("Hyperparameters are immutable, cannot assign to field.")

    def __str__(self):
        params = f",\n{INDENT}".join(
            [str_key_val(k, v) for k, v in sorted(self.items())]
        )
        return f"{self.__class__.__name__}(\n{INDENT}{params}\n)"

    def __repr__(self):
        params = ",".join(
            [
                str_key_val(k, v, color=False, single_line=True)
                for k, v in sorted(self.items())
            ]
        )
        return f"{self.__class__.__name__}({params})"
