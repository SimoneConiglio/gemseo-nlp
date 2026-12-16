# API reference

Most users only need the algorithm names and settings ({doc}`algorithms`). The classes
below are what GEMSEO instantiates.

## Libraries

```{eval-rst}
.. automodule:: gemseo_nlp.ipopt
   :members: CyIpoptLibrary, import_cyipopt
   :exclude-members: ALGORITHM_INFOS

.. automodule:: gemseo_nlp.uno
   :members: UnoLibrary
   :exclude-members: ALGORITHM_INFOS

.. automodule:: gemseo_nlp.trust_constr
   :members: TrustConstrLibrary
   :exclude-members: ALGORITHM_INFOS
```

## Settings

```{eval-rst}
.. automodule:: gemseo_nlp.settings
   :no-members:

.. autoclass:: gemseo_nlp.settings.IPOPT_LM_Settings
   :no-members:

.. autoclass:: gemseo_nlp.settings.UNO_IPM_Settings
   :no-members:

.. autoclass:: gemseo_nlp.settings.UNO_FILTERSQP_Settings
   :no-members:

.. autoclass:: gemseo_nlp.settings.UNO_FUNNELSQP_Settings
   :no-members:

.. autoclass:: gemseo_nlp.settings.TRUST_CONSTR_Settings
   :no-members:

.. autoclass:: gemseo_nlp.settings._base.BaseNLPSettings
   :no-members:
```

The fields of each settings model are listed in {doc}`algorithms`.

## Internals

```{eval-rst}
.. automodule:: gemseo_nlp._stacked_nlp
   :members: StackedNLP, TerminationGuard
```
