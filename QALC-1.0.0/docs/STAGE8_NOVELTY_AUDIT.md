# QALC — Stage 8: Scientific Novelty Audit

**Audit date:** 28 November 2026  
**Scope:** finite metallic clusters, jellium/superatoms, Mackay icosahedra, topological nanoparticles, and real-space topological diagnostics.  
**Status:** literature audit only; no new code or new numerical physics claims are made in this stage.

---

## Executive verdict

**The algorithms and most of the physical ingredients in the current QALC prototype are established. The potentially open contribution is a materials-level, systematic application—not a new invariant or a new numerical method.**

The literature already contains:

- the Bott index, Bianco–Resta local Chern marker, periodic local Chern marker, spectral localizer, spin Bott index, and finite-system \(\mathbb Z_2\) markers;
- topological-insulator nanoparticles with protected or size-quantized surface states;
- magnetic nanoparticles and nanomagnets with chiral spin textures and topological Hall responses;
- DFT-derived Chern numbers for magnetic metal nanoclusters, although those Chern numbers live in *magnetization-direction parameter space* rather than being real-space occupied-electron invariants of the cluster;
- hedgehog/antihedgehog topological charge on icosahedral arrangements of magnetic moments;
- Mackay icosahedral structures in atomically precise metal clusters; and
- a 2025 topological extension of the two-dimensional jellium model, the \(\lambda\)-jellium anomalous Hall crystal.

I did **not** identify, in the literature searched for this audit, a systematic study that takes a sequence of chemically specified, structurally relaxed Mackay metal superatoms (for example 13-, 55-, or 147-site motifs), obtains their self-consistent atomistic electronic Hamiltonians, and compares spatial Bott/local-Chern/localizer diagnostics with independently computed electronic or transport observables as size, charge, alloying, ligands, disorder, and spin-orbit coupling are varied.

That is a plausible research gap, but it is **not a proven first-in-literature claim**. It would require a deeper database-by-database search and direct contact with relevant groups before being used in a paper title or abstract.

### Overall classification

| QALC ingredient | Audit judgement |
|---|---|
| Bott, local Chern marker, spectral localizer algorithms | **ALREADY DONE** |
| Applying local topological diagnostics to finite, disordered, amorphous, or aperiodic model systems | **ALREADY DONE** |
| Topological-insulator nanoparticles and curved/spherical surface states | **ALREADY DONE** |
| Magnetic nanoparticle spin textures and topological Hall effects | **ALREADY DONE** |
| Chern numbers from DFT for magnetic metal nanoclusters | **ALREADY DONE**, but in a different parameter space |
| Icosahedral hedgehog charge from triangular solid angles | **ALREADY DONE** |
| Mackay icosahedral metal-cluster structures | **ALREADY DONE** |
| Real-space invariants on realistic Mackay/jellium metal superatoms, systematically and with observable validation | **PARTIALLY DONE / POTENTIALLY OPEN** |
| A self-consistent electronic and magnetic topological theory for chemically realistic Mackay superatoms | **GENUINELY OPEN AS A RESEARCH PROGRAMME**, subject to a more exhaustive novelty search |

---

# 1. ALREADY DONE

## 1.1 The real-space diagnostics are established mathematics

**The Bott index is not a QALC invention.** It is a standard real-space index for finite-dimensional approximations to systems with suitable position operators and boundary geometry. Hastings and Loring developed its condensed-matter use on finite tori, and Toniolo later reviewed its mathematical foundations and relation to the Chern number: [Toniolo, *Letters in Mathematical Physics* 112, 126 (2022), DOI 10.1007/s11005-022-01602-6](https://doi.org/10.1007/s11005-022-01602-6). Its use in nonperiodic and disordered systems predates this project.

**The Bianco–Resta local Chern marker is established.** Bianco and Resta introduced a position-resolved marker for two-dimensional Chern systems, including inhomogeneous samples and open-boundary calculations: [Bianco & Resta, *Physical Review B* 84, 241106(R) (2011), DOI 10.1103/PhysRevB.84.241106](https://doi.org/10.1103/PhysRevB.84.241106). The marker is a local map of an underlying two-dimensional Chern phase, not a generic integer-valued invariant for every finite object.

A periodic-boundary extension also exists. Baù and Marrazzo derived a local Chern marker for periodic two-dimensional systems using large supercells and one-point Brillouin-zone sampling, and tested it on Haldane-model superlattices containing pristine and disordered regions: [Baù & Marrazzo, *Physical Review B* 109, 014206 (2024), DOI 10.1103/PhysRevB.109.014206](https://doi.org/10.1103/PhysRevB.109.014206). This matters because the ordinary Cartesian position operator is not directly compatible with a periodic torus; a periodic marker must be constructed with the correct periodic formulation.

The discrete gauge-invariant Berry-link algorithm used in QALC's surface code is also standard. Fukui, Hatsugai, and Suzuki introduced the discretized lattice-gauge formulation for Chern numbers and spin Hall conductances: [*Journal of the Physical Society of Japan* 74, 1674 (2005), DOI 10.1143/JPSJ.74.1674](https://doi.org/10.1143/JPSJ.74.1674).

**The spin Bott index is established.** Huang and Liu developed it for quantum spin Hall phases in nonperiodic systems and applied it beyond ordinary periodic crystals, including quasicrystalline settings: [Huang & Liu, *Physical Review B* 98, 125130 (2018)](https://doi.org/10.1103/PhysRevB.98.125130).

More general local \(\mathbb Z_2\) markers for finite and periodic two-dimensional systems have since been introduced. Baù and Marrazzo give two space-resolved constructions: one generalizes a local spin-Chern marker beyond exact conservation of \(S_z\), and the other uses time-reversal symmetry directly. They test these on Kane–Mele systems with open boundaries, disorder, and topological/trivial interfaces: [Baù & Marrazzo, *Physical Review B* 110, 054203 (2024), DOI 10.1103/PhysRevB.110.054203](https://doi.org/10.1103/PhysRevB.110.054203). QALC's spin-Bott implementation is therefore a useful implementation of known machinery, not a new \(\mathbb Z_2\) invariant.

## 1.2 The spectral localizer is already used beyond gapped crystals

The spectral localizer has a substantial theory and application literature. Cerjan and Loring developed local invariants for topological metals and gapless systems, showing how the localizer and its Clifford pseudospectrum can characterize boundary-localized states and protection even in the absence of an ordinary bulk band gap: [Cerjan & Loring, *Physical Review B* 106, 064109 (2022), DOI 10.1103/PhysRevB.106.064109](https://doi.org/10.1103/PhysRevB.106.064109).

A major warning is equally important: Franca and Grushin showed that **trivial metals generically can also display spectral-localizer zero modes**. A zero mode by itself is therefore not proof of a topological metal: [Franca & Grushin, *Physical Review B* 109, 195107 (2024), DOI 10.1103/PhysRevB.109.195107](https://doi.org/10.1103/PhysRevB.109.195107).

The theory continues to develop. Cerjan and Schulz-Baldes (2026) refine the conditions under which localizer indices are valid and strengthen local criteria relevant to heterostructures, aperiodic systems, and disorder: [*ESAIM: Mathematical Modelling and Numerical Analysis* 60 (2026), 2357–2383, DOI 10.1051/m2an/2026066](https://doi.org/10.1051/m2an/2026066).

Thus, the proposed QALC combination of Bott, local Chern marker, and localizer is a valuable cross-checking workflow, but **the diagnostics themselves and their use in nonperiodic models are prior art**.

## 1.3 Finite topological nanoparticles are a mature topic

Topological-insulator nanoparticles have been studied directly. Siroki and collaborators used analytical and tight-binding methods to show that discrete nanoparticle surface states can retain the protection of planar topological-insulator surface states across different shapes and in the presence of roughness: [Siroki et al., “Protection of surface states in topological nanoparticles,” *Physical Review Materials* 1, 024201 (2017), DOI 10.1103/PhysRevMaterials.1.024201](https://doi.org/10.1103/PhysRevMaterials.1.024201).

Curved and spherical topological-insulator surfaces are also established. Imura et al. derived the effective Dirac theory on a spherical topological-insulator surface, including the spin connection and its interpretation as an effective monopole-like gauge field: [Imura et al., “Spherical topological insulator,” *Physical Review B* 86, 235119 (2012), DOI 10.1103/PhysRevB.86.235119](https://doi.org/10.1103/PhysRevB.86.235119). Later work studied size quantization and optical transitions in spherical topological-insulator nanoparticles: [Gioia et al., *Physical Review B* 100, 205417 (2019), DOI 10.1103/PhysRevB.100.205417](https://doi.org/10.1103/PhysRevB.100.205417).

The broader nanomaterials field—including nanoribbons, nanowires, nanoplates, and finite topological-insulator structures—is reviewed by Liu, Williams, and Cha: [“Topological nanomaterials,” *Nature Reviews Materials* 4, 479–496 (2019), DOI 10.1038/s41578-019-0113-4](https://doi.org/10.1038/s41578-019-0113-4).

So QALC cannot claim to be the first to study topology in nanoparticles, finite topological-insulator particles, or curved topological surfaces.

## 1.4 Magnetic nanoparticles already host chiral textures and topological Hall responses

This is particularly close to QALC's magnetic-surface motivation.

Pahari et al. studied B20-ordered CoSi nanomagnets with average size around 11.6 nm. They combined experiment and theory and attributed a topological Hall response to chiral spin textures concentrated near the cluster shells: [“Peripheral chiral spin textures and topological Hall effect in CoSi nanomagnets,” *Physical Review Materials* 5, 124418 (2021), DOI 10.1103/PhysRevMaterials.5.124418](https://doi.org/10.1103/PhysRevMaterials.5.124418).

Ullah et al. studied exchange-coupled cobalt nanoparticles with average particle size around 13.7 nm, measured topological Hall behavior and Berry-phase hysteresis, and used micromagnetic calculations to identify chiral domains quantified by an integer skyrmion number: [“Topological phase transitions and Berry-phase hysteresis in exchange-coupled nanomagnets,” *Physical Review B* 106, 134430 (2022), DOI 10.1103/PhysRevB.106.134430](https://doi.org/10.1103/PhysRevB.106.134430).

These papers do not implement QALC's Bott/local-Chern/localizer trio on Mackay jellium clusters, but they establish that magnetic textures and topological Hall effects in finite magnetic nanoparticles are not unexplored.

## 1.5 DFT Chern numbers for magnetic metal nanoclusters predate QALC

A particularly important paper is Strandberg, Canali, and MacDonald, “Calculation of Chern number spin Hamiltonians for magnetic nano-clusters by DFT methods,” *Physical Review B* 77, 174416 (2008), DOI [10.1103/PhysRevB.77.174416](https://doi.org/10.1103/PhysRevB.77.174416).

They combine first-principles calculations with an effective giant-spin Hamiltonian for ferromagnetic metal nanoclusters. By constraining and varying the Kohn–Sham magnetization direction, they calculate Berry curvature over the sphere of magnetization directions and obtain a Chern number for the effective spin problem. The studied clusters include small Co, Rh, Ni, Pd, Mn–N, and Co–Fe clusters.

**Crucial distinction:** this is a Chern number over a *parameter sphere of magnetization directions*. It is not the spatial Bott index, Bianco–Resta marker, or spectral-localizer index of the occupied electronic states in the finite cluster's real-space coordinates. Nonetheless, any claim that Chern topology has never been studied in DFT metal nanoclusters would be false.

## 1.6 Icosahedral hedgehog charge is already known

Watanabe studied magnetic order in a Tb-based icosahedral quasicrystal. The twelve Tb moments on an icosahedron form hedgehog or antihedgehog textures, and the topological charge is calculated by summing the oriented solid angles of triangles formed by neighboring moments. The reported charges are +1 and −1: [Watanabe, “Magnetism and topology in Tb-based icosahedral quasicrystal,” *Scientific Reports* 11, 17679 (2021), DOI 10.1038/s41598-021-97024-w](https://doi.org/10.1038/s41598-021-97024-w).

This is a close precedent for the **geometric part** of QALC's surface-spin construction: an icosahedral triangulation, spin directions on its vertices, and a solid-angle degree. QALC's discrete spinor Berry links provide a useful electronic line-bundle representation and a face-by-face consistency check, but the integer degree of an icosahedral hedgehog is not new.

## 1.7 Mackay icosahedra are established metal-cluster structures

The 13-, 55-, and 147-atom Mackay shell counts are familiar geometrical magic sizes. A 2023 *Chemical Society Reviews* article documents atomically precise metal-containing clusters with Mackay structures, including Pd\(_{55}\), Pd\(_{145}\), Cu\(_{43}\)Al\(_{12}\), and the three complete Mackay shells in (AuAg)\(_{267}\): [“Platonic and Archimedean solids in discrete metal-containing clusters,” DOI 10.1039/D2CS00582D](https://doi.org/10.1039/D2CS00582D).

The geometry and magic-number formula are therefore not novel. What remains potentially interesting is what happens to the *electronic topology and measurable response* when those real structures are modeled with realistic electronic Hamiltonians.

## 1.8 Jellium and Chern topology have already been combined in a broader model setting

Soejima et al. introduced the two-dimensional \(\lambda\)-jellium model for the anomalous Hall crystal, a topological extension of the Wigner-crystal problem with nonzero Chern number and self-consistent Hartree–Fock phase diagrams: [“\(\lambda\)-Jellium Model for the Anomalous Hall Crystal,” *Physical Review Letters* 135, 186505 (2025), DOI 10.1103/x53d-12s6](https://doi.org/10.1103/x53d-12s6).

This is not a study of a finite 13/55/147-atom metal superatom. It does, however, mean that “topology plus jellium” is not an untouched conceptual combination.

---

# 2. PARTIALLY DONE

## 2.1 Real-space topology on finite and nonperiodic systems: done generally, not yet matched to the target material class

There is a large body of work on disordered Chern insulators, amorphous topological systems, quasicrystals, topological heterojunctions, and finite nanoflakes. QALC's validated QWZ/Haldane/Kane–Mele benchmarks and local markers sit inside this established framework.

The literature search did not locate a direct systematic treatment that matches all of the following at once:

1. atomically specified and chemically realistic Mackay metal superatoms;
2. finite, nonperiodic real-space electronic Hamiltonians from first-principles calculations or a controlled Wannier reduction;
3. several complementary spatial diagnostics (local Chern marker, spectral localizer, and an applicable Bott or symmetry-class invariant);
4. size, structural, chemical, and disorder sweeps; and
5. validation against an independently calculated physical response.

That is a narrower statement than saying no one has ever used one of these tools on a finite cluster.

## 2.2 Ab-initio spectral-localizer capability now exists in CP2K

An important development for any future QALC project is the current CP2K trunk documentation. It describes a `SPECTRAL_LOCALIZER` property calculated after SCF from the converged GPW/GAPW Hamiltonian and atomic-orbital overlap. For isolated finite systems, it uses analytic Cartesian AO moments; for a two-dimensional class-A calculation, the index is half the signature of the corresponding localizer. The manual explicitly calls the result a **finite-basis local index and protection gap**, not a bulk-gap certificate, and requires convergence checks with basis, system size, and position/energy scale.

The current input documentation further states that its three-dimensional localizer path is for a strong local \(\mathbb Z_2\) index (class AII), not a generic strong three-dimensional class-A Chern number. Sources: [CP2K spectral-localizer guide](https://manual.cp2k.org/trunk/methods/properties/spectral_localizer.html) and [CP2K `SPECTRAL_LOCALIZER` input reference](https://manual.cp2k.org/trunk/CP2K_INPUT/FORCE_EVAL/PROPERTIES/SPECTRAL_LOCALIZER.html).

This is important prior software capability. It does **not** by itself show that CP2K or the literature has already published a systematic study of Mackay/jellium superatoms using these diagnostics. But it means QALC should not claim to be the first to connect an ab-initio AO Hamiltonian to a finite-system spectral localizer. A credible next step would be to interoperate with such a code rather than reimplement its entire electronic-structure stack.

## 2.3 The surface-spinor construction is a standard mechanism placed on a particular mesh

QALC's outer-shell model places a smooth exchange texture on a triangulated sphere, defines a local spin eigenstate, and calculates the first Chern number of the resulting spinor line bundle. Its Berry links are closely related to the standard FHS discretization, and its integrated degree is the degree of the map \(\widehat{\mathbf d}:S^2\to S^2\).

The literature already contains spherical topological-insulator surface spinors and icosahedral hedgehog spin textures. The QALC implementation adds a useful consistency check between spinor Berry flux and oriented solid angle, and demonstrates an adiabatic projected hopping model on the Mackay outer-shell meshes. That is a specific numerical construction, but not yet a new topological phase or a new invariant.

The distinction matters: the present integer is the Chern number of the *local spinor bundle defined by the imposed exchange texture*. It is not automatically the Chern number of occupied itinerant-electron bands, and it does not by itself imply quantized Hall conductance. A self-consistent spin texture and a demonstrated electronic response would be needed for a stronger physical claim.

## 2.4 “Topology in nanoparticles” is established, but the material and diagnostic combination differs

Topological-insulator nanoparticles, magnetic nanomagnets, and curved spin textures are all studied. The less-established area is their intersection with atomically precise Mackay metal superatoms, realistic electronic-structure calculations, and carefully qualified real-space indices.

This is where QALC might make a contribution after substantial new work—not by simply putting a known spin texture on an icosahedron.

## 2.5 The present QALC finite-cluster model is a prototype, not a metal-superatom calculation

The current Stage 6 Mackay model has idealized coordinates, one orbital per vertex, nearest-neighbor hopping, a uniform onsite term, and a prescribed Peierls phase. It does not yet include:

- a specified chemical composition or atom-specific potentials;
- ligand shells or passivation;
- relaxed atomic positions;
- multiple s/p/d orbitals or spin-orbit terms on a realistic atomistic basis;
- self-consistent charge density, Hartree/exchange-correlation, or explicit Coulomb interactions;
- a material-derived exchange field or self-consistent spin texture.

Consequently, this code is not presently an *ab initio* electronic-structure calculator. It is a finite tight-binding and topology research prototype. The QALC name may remain as a project name, but external descriptions should not call the implemented calculations ab initio until an actual first-principles interface is delivered.

---

# 3. GENUINELY OPEN — defensible research directions

These are candidate research problems, not claims that QALC has solved them. The “open” label means that this audit did not identify a direct prior study with the stated combination and scope; it is not a proof of nonexistence.

## 3.1 A systematic real-space topological study of realistic Mackay metal superatoms

**Candidate central question:**

> Do atomically precise, chemically realistic Mackay icosahedral metal clusters support robust local topological electronic structure, and can a suitable finite-system invariant predict an independently measurable electronic response?

A credible study would select actual systems with crystallographic structures—rather than ideal points generated from a Mackay formula—and calculate their electronic structure with DFT or another controlled first-principles method. It would then compare the resulting AO/Wannier Hamiltonian with spatial markers and response calculations across size, composition, charge state, and environment.

This is the strongest candidate for a QALC research programme. The novelty would lie in the *systematic material-specific study and cross-validation*, not in the definition of Bott, Chern-marker, or localizer algorithms.

## 3.2 Resolve the correct topology for a finite three-dimensional cluster

The original Mackay object is a finite three-dimensional cluster. It is not valid to apply a two-dimensional Bott index to its arbitrary XY projection and call the result a three-dimensional bulk invariant. Stable class-A band topology has no strong integer Chern invariant in three spatial dimensions; weak Chern indices require a periodic structure with appropriate two-dimensional Brillouin-zone subtori.

A real finite cluster must be classified using its actual symmetries and degrees of freedom. Possible routes include:

- **Class AII / time-reversal with spin-orbit coupling:** a finite-system \(\mathbb Z_2\) diagnostic, for which CP2K's current three-dimensional localizer documentation is directly relevant;
- **local class-A diagnostics:** a two-coordinate localizer can answer a local planar question, but must not be promoted to a global three-dimensional strong invariant;
- **Hopf or crystalline topology:** only if the Hamiltonian has the required band structure and exact symmetries, followed by a corresponding invariant;
- **spin-texture topology:** report the real-space texture degree separately from occupied-electron band topology.

The research problem is to determine which, if any, invariant is physically appropriate for a specified cluster Hamiltonian, and whether it is stable under structural and chemical perturbations.

## 3.3 Couple magnetic order and itinerant electrons self-consistently on Mackay shells

The current texture \(\mathbf d_\mu(\mathbf r)=(x,y,z+\mu)\) is prescribed analytically. A more meaningful physical problem is to derive the magnetic configuration from a microscopic or calibrated spin model—including exchange, anisotropy, Dzyaloshinskii–Moriya interactions where allowed, dipolar interactions, spin-orbit coupling, ligand effects, and applied fields—and then couple that configuration to itinerant electrons.

The resulting programme would compare:

1. the spin-texture degree / scalar chirality;
2. the Berry phases in the projected electronic hopping;
3. the occupied-state localizer or other correct invariant;
4. the calculated Kubo Hall response, anomalous/topological Hall signal, or optical response.

These quantities are related but not identical. Establishing when the spin-texture degree does—or does not—produce a robust electronic response would be substantially more interesting than reproducing the degree of an imposed hedgehog map.

## 3.4 Establish convergence and false-positive controls for metallic clusters

A metal may have no global insulating gap. The spectral localizer can still be informative in metallic settings, but localizer zero modes can also occur in trivial metals. A credible cluster study must therefore report more than a nonzero index or a near-zero localizer eigenvalue.

At minimum, it should sweep and report:

- Fermi energy / query energy;
- localizer scale \(\kappa\), position, and localizer gap;
- basis and atomic-orbital overlap conditioning;
- cluster size and geometry relaxation;
- charge state, alloy disorder, ligands, surface passivation, and spin-orbit strength;
- localization and spectral gap near the same energy;
- an independent response calculation or a clearly stated absence of one.

The trivial-metal localizer-zero-mode result of Franca and Grushin makes this a necessary control, not an optional robustness extra.

## 3.5 Compare jellium superatom predictions with atomistic chemistry

A useful open bridge is between the spherical/ellipsoidal jellium description of delocalized electrons and atomistically precise clusters with Mackay, decahedral, or cuboctahedral structures. One could test whether a topological feature survives when the continuum shell model is replaced by realistic atomic orbitals, alloy order, ligands, and relaxed geometry.

The 2025 \(\lambda\)-jellium anomalous Hall crystal shows that a topological jellium-derived model is possible, but it does not answer the finite atomistic superatom question. A study that compares continuum jellium, tight-binding/Wannier, and all-electron/GPW-GAPW results for the same cluster family could be worthwhile.

---

# 4. What is specifically novel in the current QALC implementation?

At present, the following are **engineering or validation contributions**, not established scientific discoveries:

1. A single codebase that puts a diagonal analytic reference solver, symbolic-law auditing, sentinels, sparse tight-binding, Cayley propagation, 2D real-space diagnostics, spinful models, and ideal Mackay geometry behind a common interface.
2. A tested comparison of Bott, local Chern markers, and spectral-localizer signs on QWZ/Haldane benchmarks, with an explicit sign-convention amendment.
3. A finite Mackay-shell geometry generator and predeclared Peierls-field sweep with projector-based radial localization measurements.
4. A triangulated-sphere spinor-bundle calculation cross-checked face by face against oriented solid angles and compared with an adiabatic projected hopping Hamiltonian.
5. A local API and consolidated regression tests that preserve `UNDEFINED` states instead of forcing invalid invariants.

These may be useful as an open-source computational framework. They do not yet establish a new topological phase, a new invariant, a new material prediction, or a first-principles result.

### Necessary technical qualifications before publication

- **Stage 4 sign convention:** QALC amended the Bott commutator order and the spectral-localizer \(Y\)-orientation to align with the chosen Bianco–Resta and Berry-connection convention. This is a legitimate convention choice only when every definition is stated consistently. A paper must derive the signs from one declared orientation and reproduce an independent analytic Chern number; it must not describe the changed signs as a new invariant.
- **Stage 5 Haldane benchmark:** the total \(\pm1\) acceptance model is spin-selective with an empty spectator sector. A conventional spin-degenerate Haldane term produces two copies and total Chern \(\pm2\). The benchmark must be labelled as a spin-polarized construction, not as the generic spin-degenerate Haldane model.
- **Stage 6 surface number:** the \(+1\) integer is the degree/Chern number of the imposed local spinor line bundle on the outer triangulated sphere. It is not a Chern invariant of the full three-dimensional Mackay cluster and is not, by itself, a quantized Hall response.
- **Stage 6 radial localization:** the current larger-cluster results do not establish robust surface enrichment. This is a null result, not an edge-state discovery.
- **Ab-initio terminology:** the current solver is model-Hamiltonian/tight-binding code. There is no self-consistent DFT or Hartree–Fock engine in the delivered implementation.

---

# 5. Recommended next research plan

The next phase should not be “add more topological indices.” It should be to obtain a material-derived Hamiltonian and test whether any topological diagnosis survives.

### Priority 1 — Choose one real cluster family

Choose a chemically specified system with known structure and tractable size. The literature contains experimentally resolved Mackay-related metal clusters; the 55- and 147-atom motifs are not merely geometric thought experiments. Decide explicitly whether the target is a neutral bare cluster, a charged superatom, or a ligand-protected cluster. These are different Hamiltonians and should not be conflated.

### Priority 2 — Obtain first-principles electronic structure

Use an existing electronic-structure package (for example CP2K) to calculate relaxed atomic geometry and the converged Hamiltonian/overlap. Preserve spin, spin-orbit coupling, and non-orthogonal AO metric information where needed. Alternatively construct a Wannier/tight-binding model and validate its low-energy spectrum against the ab-initio calculation.

### Priority 3 — Select the invariant after classifying the system

Determine the symmetry class, dimensionality, and whether the Fermi energy is gapped. Use a 2D Chern marker only for a well-defined 2D sector or local 2D problem. Use a finite 3D AII \(\mathbb Z_2\) method only if time-reversal symmetry and the required gap assumptions hold. Treat metals with localizer pseudospectrum and protection-gap criteria, including trivial-metal controls.

### Priority 4 — Cross-check against observables

Compute local density of states, orbital/spin moments, optical transitions, and an appropriate Kubo/Hall response. A marker alone is not the observable. Test whether any predicted signature survives geometry relaxation, alloying, ligand effects, disorder, and finite temperature where feasible.

### Priority 5 — Scale and compare models

Compare at least three descriptions of the *same* family: (i) simple tight-binding, (ii) Wannier-derived Hamiltonian, and (iii) the original ab-initio AO calculation. Track which signatures survive. Only then decide whether Mackay geometry or jellium shell structure contributes something distinctive.

---

# 6. Final novelty judgement

**What QALC cannot claim:**

- first use of Bott/local-Chern/localizer methods in finite or nonperiodic systems;
- first topological nanoparticle or spherical topological surface model;
- first topological Hall response from a magnetic nanoparticle;
- first DFT Chern calculation involving a magnetic metal nanocluster;
- first topological charge on an icosahedral hedgehog texture;
- first topological jellium-derived model;
- first Mackay icosahedral metal cluster.

**What QALC may be able to claim after new calculations:**

> A systematic, symmetry-correct, first-principles real-space topology and response study of a specified family of finite Mackay icosahedral metal superatoms, including convergence, disorder/chemical robustness, and cross-validation between local markers, spectral-localizer diagnostics, and electronic observables.

That claim is not established by the current code. The current prototype is a useful foundation for attempting it.

**Recommendation:** do not write a novelty claim or paper abstract yet. First complete one material-specific ab-initio case study and rerun the literature search with the chosen chemical formula, charge state, ligand environment, and target invariant.

---

# Selected references

1. R. Bianco and R. Resta, “Mapping topological order in coordinate space,” *Phys. Rev. B* **84**, 241106(R) (2011). [DOI](https://doi.org/10.1103/PhysRevB.84.241106).
2. N. Baù and A. Marrazzo, “Local Chern marker for periodic systems,” *Phys. Rev. B* **109**, 014206 (2024). [DOI](https://doi.org/10.1103/PhysRevB.109.014206).
3. T. Fukui, Y. Hatsugai, and H. Suzuki, “Chern Numbers in Discretized Brillouin Zone,” *J. Phys. Soc. Jpn.* **74**, 1674 (2005). [DOI](https://doi.org/10.1143/JPSJ.74.1674).
4. H. Huang and F. Liu, “Theory of spin Bott index for quantum spin Hall states in nonperiodic systems,” *Phys. Rev. B* **98**, 125130 (2018). [DOI](https://doi.org/10.1103/PhysRevB.98.125130).
5. N. Baù and A. Marrazzo, “Theory of local \(\mathbb Z_2\) topological markers for finite and periodic two-dimensional systems,” *Phys. Rev. B* **110**, 054203 (2024). [DOI](https://doi.org/10.1103/PhysRevB.110.054203).
6. A. W. Cerjan and T. A. Loring, “Local invariants identify topology in metals and gapless systems,” *Phys. Rev. B* **106**, 064109 (2022). [DOI](https://doi.org/10.1103/PhysRevB.106.064109).
7. S. Franca and A. G. Grushin, “Topological zero-modes of the spectral localizer of trivial metals,” *Phys. Rev. B* **109**, 195107 (2024). [DOI](https://doi.org/10.1103/PhysRevB.109.195107).
8. A. Cerjan and H. Schulz-Baldes, “Detecting local topology with the spectral localizer,” *ESAIM: M2AN* **60**, 2357–2383 (2026). [DOI](https://doi.org/10.1051/m2an/2026066).
9. G. Siroki et al., “Protection of surface states in topological nanoparticles,” *Phys. Rev. Materials* **1**, 024201 (2017). [DOI](https://doi.org/10.1103/PhysRevMaterials.1.024201).
10. K.-I. Imura et al., “Spherical topological insulator,” *Phys. Rev. B* **86**, 235119 (2012). [DOI](https://doi.org/10.1103/PhysRevB.86.235119).
11. L. Gioia et al., “Spherical topological insulator nanoparticles: Quantum size effects and optical transitions,” *Phys. Rev. B* **100**, 205417 (2019). [DOI](https://doi.org/10.1103/PhysRevB.100.205417).
12. P. Liu, J. R. Williams, and J. J. Cha, “Topological nanomaterials,” *Nature Reviews Materials* **4**, 479–496 (2019). [DOI](https://doi.org/10.1038/s41578-019-0113-4).
13. R. Pahari et al., “Peripheral chiral spin textures and topological Hall effect in CoSi nanomagnets,” *Phys. Rev. Materials* **5**, 124418 (2021). [DOI](https://doi.org/10.1103/PhysRevMaterials.5.124418).
14. A. Ullah et al., “Topological phase transitions and Berry-phase hysteresis in exchange-coupled nanomagnets,” *Phys. Rev. B* **106**, 134430 (2022). [DOI](https://doi.org/10.1103/PhysRevB.106.134430).
15. T. O. Strandberg, C. M. Canali, and A. H. MacDonald, “Calculation of Chern number spin Hamiltonians for magnetic nano-clusters by DFT methods,” *Phys. Rev. B* **77**, 174416 (2008). [DOI](https://doi.org/10.1103/PhysRevB.77.174416).
16. S. Watanabe, “Magnetism and topology in Tb-based icosahedral quasicrystal,” *Scientific Reports* **11**, 17679 (2021). [DOI](https://doi.org/10.1038/s41598-021-97024-w).
17. “Platonic and Archimedean solids in discrete metal-containing clusters,” *Chemical Society Reviews* (2023). [DOI](https://doi.org/10.1039/D2CS00582D).
18. R. Antoine, M. Broyer, and P. Dugourd, “Metal nanoclusters: from fundamental aspects to electronic properties and optical applications,” *Science and Technology of Advanced Materials* **24** (2023). [DOI](https://doi.org/10.1080/14686996.2023.2222546).
19. T. Soejima et al., “\(\lambda\)-Jellium Model for the Anomalous Hall Crystal,” *Phys. Rev. Lett.* **135**, 186505 (2025). [DOI](https://doi.org/10.1103/x53d-12s6).
20. CP2K, “Spectral localizers” and `SPECTRAL_LOCALIZER` input reference, current trunk documentation (accessed 28 November 2026). [Method guide](https://manual.cp2k.org/trunk/methods/properties/spectral_localizer.html); [input reference](https://manual.cp2k.org/trunk/CP2K_INPUT/FORCE_EVAL/PROPERTIES/SPECTRAL_LOCALIZER.html).
21. D. Toniolo, “On the Bott index of unitary matrices on a finite torus,” *Letters in Mathematical Physics* **112**, 126 (2022). [DOI](https://doi.org/10.1007/s11005-022-01602-6).

---

## Scope and search limitations

This is a focused literature audit, not a formal systematic review. Search covered journal and publisher records, APS/PRB/PRL, Nature, RSC, open-access records, and the current CP2K documentation, using combinations of “Bott index,” “local Chern marker,” “spectral localizer,” “finite metal cluster,” “jellium superatom,” “Mackay icosahedron,” “topological nanoparticle,” “icosahedral hedgehog,” “DFT Chern nanocluster,” and related terms. The search was current to **28 November 2026**.

A negative search result is not proof that no relevant paper exists. In particular, cluster chemistry literature may use terminology such as superatom, ligand-protected nanocluster, magic-number cluster, or molecular metal cluster without using the word “jellium.” Before a publication-level “first” claim, repeat the search with the exact chemical composition and charge state selected for the next study, inspect citation networks of the closest papers, and consult specialist literature databases.
