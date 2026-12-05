Import("env")
import os

lib_cpp = os.path.join(
    env.subst("$PROJECT_LIBDEPS_DIR"),
    env.subst("$PIOENV"),
    "SparkFun Bio Sensor Hub Library",
    "src",
    "SparkFun_Bio_Sensor_Hub_Library.cpp",
)

replacements = {
    "_i2cPort->write(_writeVal[i] >> 24);": "_i2cPort->write(static_cast<uint8_t>(_writeVal[i] >> 24));",
    "_i2cPort->write(_writeVal[i] >> 16);": "_i2cPort->write(static_cast<uint8_t>(_writeVal[i] >> 16));",
    "_i2cPort->write(_writeVal[i] >> 8);": "_i2cPort->write(static_cast<uint8_t>(_writeVal[i] >> 8));",
    "_i2cPort->write(_writeVal[i]);": "_i2cPort->write(static_cast<uint8_t>(_writeVal[i]));",
}

if os.path.exists(lib_cpp):
    with open(lib_cpp, "r", encoding="utf-8") as f:
        content = f.read()
    updated = content
    for old, new in replacements.items():
        updated = updated.replace(old, new)
    if updated != content:
        with open(lib_cpp, "w", encoding="utf-8") as f:
            f.write(updated)
        print("Patched SparkFun_Bio_Sensor_Hub_Library.cpp for MbedI2C::write overload.")