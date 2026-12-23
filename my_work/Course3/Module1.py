import modern_robotics as mr
import numpy as np

def inercia_esfera(radio, densidad):
    masa = densidad * (4/3) * np.pi * radio**3  
    i = ((2/5)*masa*radio**2)
    I = np.diag([i, i, i])
    return masa, I

def inercia_cilindro(radio, altura, densidad):
    masa = densidad * np.pi * radio**2 * altura
    ix = masa * (3*radio**2 + altura**2) / 12
    iy = masa * (3*radio**2 + altura**2) / 12
    iz = masa * radio**2 / 12
    I = np.diag([ix, iy, iz])
    return masa, I


def move_center_of_mass(I, mass, vector):
    # Calcular el nuevo tensor de inercia usando el teorema de Steiner
    distsance_matrix = vector.T @ vector * np.eye(3) - np.outer(vector, vector)
    I_new = I + mass * distsance_matrix
    return I_new

if __name__ == "__main__":
    densidad_esfera = 5600
    radio_esfera = 0.1
    masa_esfera, I_esfera = inercia_esfera(radio_esfera, densidad_esfera)
    print("Inercia de la esfera:\n", I_esfera)
    print("Masa de la esfera:\n", masa_esfera)

    densidad_cilindro = 5600
    radio_cilindro = 0.02
    altura_cilindro = 0.2
    masa_cilindro, I_cilindro = inercia_cilindro(radio_cilindro, altura_cilindro, densidad_cilindro)
    print("Inercia del cilindro:\n", I_cilindro)
    print("Masa del cilindro:\n", masa_cilindro)

    displ1 = np.array([0, 0, 0.2])
    displ2 = np.array([0, 0, -0.2])

    masa_esfera = densidad_esfera * (4/3) * np.pi * radio_esfera**3
    I_esfera_desplazado1 = move_center_of_mass(I_esfera, masa_esfera, displ1)
    I_esfera_desplazado2 = move_center_of_mass(I_esfera, masa_esfera, displ2)
    print("Inercia de la esfera desplazada 1:\n", I_esfera_desplazado1)
    print("Inercia de la esfera desplazada 2:\n", I_esfera_desplazado2)
    I_total = I_esfera_desplazado1 + I_esfera_desplazado2 + I_cilindro
    print("Inercia total:\n", I_total)
