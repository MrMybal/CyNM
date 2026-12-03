# CI dependency access

CyNNL is a separate private repository. The default GITHUB_TOKEN issued for
CyNM cannot check out that repository. Configure a repository Actions secret
named **CYNNL_READ_TOKEN** before running the CPU, Lavapipe or self-hosted GPU
jobs. The documentation job does not need it.

Create a fine-grained GitHub token restricted to MrMybal/CyNNL with repository
contents read access, then add it under **CyNM → Settings → Secrets and variables
→ Actions → New repository secret**. Set its expiration according to your
maintenance policy. Enter the value directly in GitHub; do not put it in source
files, documentation or commit messages. Rerun the workflow after configuring it.

The workflow passes this secret only to the CyNNL checkout. CyNM's own checkout
continues to use its normal job token. No personal development credential is
bundled with the project.

## Accès à la dépendance de CI

CyNNL est un dépôt privé distinct. Le GITHUB_TOKEN automatique de CyNM ne peut
pas le cloner. Configurez un secret Actions du dépôt nommé **CYNNL_READ_TOKEN**
avant de lancer les jobs CPU, Lavapipe ou GPU auto-hébergé. Le job documentaire
n’en a pas besoin.

Créez un jeton GitHub finement limité à MrMybal/CyNNL, avec lecture du contenu
du dépôt, puis ajoutez-le dans **CyNM → Settings → Secrets and variables → Actions
→ New repository secret**. Choisissez son expiration selon votre politique de
maintenance. Saisissez sa valeur directement sur GitHub, jamais dans les sources,
la documentation ou les messages de commit. Relancez le workflow après ce réglage.

Le secret est transmis uniquement au checkout de CyNNL. Le checkout de CyNM
conserve le jeton normal du job. Aucun identifiant de développement personnel
n’est livré avec le projet.
