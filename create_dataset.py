import os

import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

from py_fem.meshing.structured_mesh import StructuredMesh
from py_fem.materials.linear_elastic_material import LinearElasticMaterial
from py_fem.solvers.linear_solver import LinearSolver

DATA_PATH = "./data/uniform_8192_200_220"
SAMPLE_SIZE = 8192

def get_displacements(E :np.float64) -> np.ndarray:
    nu = 0.3   # Poisson's Ratio
    t = 0.2   # Plate Thickness
    p_load1 = 150 # 150 (Kn) at free end
    p_load2 = 150 # 150 (Kn) at free end
    p_load3 = 100  # 100 (Kn) at free end
    material = LinearElasticMaterial(E=E, nu=nu) # Define material properties

    # Define beam dimensions and create a structured mesh
    length_x = 2  # Length of the beam (m)
    height_y = 2  # Height of the beam (m)
    num_x = 6       # Number of elements along the length
    num_y = 6       # Number of elements along the height

    mesh = StructuredMesh(length_x, height_y, num_x, num_y, t, element_type='quad', material=material)

    # Define external force vector
    external_forces = np.zeros(mesh.total_dof)

    # Apply a point load at the center node (edge of the beam)
    edge_node_index = (num_x + 1) * num_y + 4  # edge node index
    edge_dof_y = mesh.nodes[edge_node_index].get_dof_indices()[1]  # Vertical DOF of center node
    external_forces[edge_dof_y] = -p_load1  # Apply load (negative for downward force)

    # Apply a point load at the center node (edge of the beam)
    edge_node_index = (num_x + 1) * num_y + num_x  # edge node index
    edge_dof_y = mesh.nodes[edge_node_index].get_dof_indices()[0]  # Vertical DOF of center node
    external_forces[edge_dof_y] = -p_load2  # Apply load (negative for downward force)

    
    # Apply a point load at the center node (edge of the beam)
    edge_node_index = (num_x + 1) * 4 + num_x  # edge node index
    edge_dof_y = mesh.nodes[edge_node_index].get_dof_indices()[0]  # Vertical DOF of center node
    external_forces[edge_dof_y] = -p_load3  # Apply load (negative for downward force)

    # Define boundary conditions (fix left nodes)
    boundary_conditions = {}
    left_node = mesh.nodes[(num_x + 1) * 0 + 0]
    right_node = mesh.nodes[(num_x + 1) * 0 + num_x]

    # Fix horizontal and vertical displacement at left end
    boundary_conditions[left_node.get_dof_indices()[0]] = 0
    boundary_conditions[left_node.get_dof_indices()[1]] = 0
    boundary_conditions[right_node.get_dof_indices()[1]] = 0

    # Initialize and run the linear solver
    solver = LinearSolver(mesh)
    displacements = solver.solve(external_forces, boundary_conditions)

    return displacements

def create_dataset():

    try:
        os.mkdir(DATA_PATH)
    except FileExistsError:
        pass

    uniform_sampler = stats.Uniform(a=200e6, b=220e6)

    young_data = uniform_sampler.sample((SAMPLE_SIZE, 1))
    np.save(f"{DATA_PATH}/young_data", young_data)    

    disp_data = np.zeros((SAMPLE_SIZE, *get_displacements(young_data[0]).shape))

    for i, young_modulus in enumerate(young_data):
        disp_data[i] = get_displacements(young_modulus)
        
    np.save(f"{DATA_PATH}/disp_data", disp_data)

if __name__ == "__main__":
    create_dataset()
    