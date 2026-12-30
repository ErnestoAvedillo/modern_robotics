#!/bin/bash
# Actualiza los archivos Xacro en el directorio dado como argumento $1
set -euo pipefail

if [ $# -ne 1 ] || [ ! -d "$1" ]; then
    echo "Uso: $0 <carpeta_description>" >&2
    exit 1
fi
# prefijo xacro: y namespace correcto
find $1 -name '*.xacro' -exec sed -i -E 's#<(/?)(insert_block|property)([ >])#<\1xacro:\2\3#g; s#xmlns:xacro="[^"]*"#xmlns:xacro="http://www.ros.org/wiki/xacro"#' {} +

# añadir el namespace donde no existe
grep -rL 'xmlns:xacro' $1 --include='*.xacro' | xargs -r sed -i 's#<robot#<robot xmlns:xacro="http://www.ros.org/wiki/xacro"#'

# propiedad sin nombre
sed -i '/xacro:property name=""/d' $1/urdf/youbot_base/base.transmission.xacro