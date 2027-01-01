# FiberNet 4.92.19

## Periodic Maxwell material histories

Long holds and very short admissible increments now use a stable elastic branch state and stored-energy increment. The Python API and constitutive model are unchanged. Energy balance and finite-state checks remain in place.

Synthetic regression cases cover scaled three-dimensional cells, passive multi-branch relaxation and exact local material increments.

See [API layers](API_LAYERS.md) for API navigation. Time-discretization accuracy still requires refining the prescribed strain path.
